"""SwanLab logging shared by live training and historical CSV imports."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import uuid
import warnings
import xml.etree.ElementTree as ET


def add_tracking_args(parser):
    parser.add_argument('--swanlab_mode', choices=('online', 'offline', 'disabled'),
                        default=os.environ.get('SWANLAB_MODE', 'online'))
    parser.add_argument('--no_swanlab', dest='swanlab_mode', action='store_const', const='disabled',
                        help='disable SwanLab for this invocation')
    parser.add_argument('--swanlab_project', default=os.environ.get('SWANLAB_PROJECT', 'blinkmimic'))
    parser.add_argument('--swanlab_workspace', default=os.environ.get('SWANLAB_WORKSPACE'))
    parser.add_argument('--swanlab_name', default=None, help='default: task directory / timestamp')


def probe_metrics(failures, trials, lead, source_iteration):
    if trials <= 0 or not 0 <= failures <= trials:
        raise ValueError('Invalid probe counts')
    return {'eprobe/failures': failures, 'eprobe/trials': trials,
            'eprobe/success_rate': 1 - failures / trials, 'eprobe/lead_frames': lead,
            'eprobe/source_iteration': source_iteration}


def history_records(directory):
    """Merge training and async probe metrics using their actual application iterations."""
    directory = Path(directory)
    events = {}
    with (directory / 'train_log.csv').open() as f:
        for row in csv.DictReader(f):
            step = int(row['iteration'])
            metrics = {}
            for key, value in row.items():
                if value not in (None, ''):
                    number = float(value)
                    if math.isfinite(number):
                        metrics[key] = number
            events.setdefault(step, {}).update(metrics)
    stdout = directory / 'stdout.log'
    if stdout.exists():
        pattern = re.compile(r'--eprobe it (\d+): lead (\d+) \| (\d+)/(\d+) failures')
        for line in stdout.read_text().splitlines():
            match = pattern.search(line)
            if match:
                iteration, lead, failures, trials = map(int, match.groups())
                applied = re.search(r'applied at it (\d+)', line)
                step = int(applied[1]) if applied else iteration
                events.setdefault(step, {}).update(probe_metrics(failures, trials, lead, iteration))
    yield from sorted(events.items())


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class SwanLabTracker:
    def __init__(self, directory, config, *, project='blinkmimic', workspace=None,
                 mode='online', name=None, historical=False, strict=False):
        self.directory = Path(directory)
        self.mode, self.strict, self.run = mode, strict, None
        self.metadata_path = self.directory / 'swanlab_run.json'
        self.metadata = {}
        if mode == 'disabled':
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text())
            if self.metadata.get('project') != project or self.metadata.get('workspace') != workspace:
                raise ValueError('This log directory already belongs to a different SwanLab project/workspace')
        self.metadata.update(id=self.metadata.get('id', uuid.uuid4().hex[:21]), project=project,
                             workspace=workspace, name=name or f'{self.directory.parent.name}/{self.directory.name}')
        _write_json(self.metadata_path, self.metadata)
        try:
            import swanlab
            settings = dict(interactive=False, on_online_error='raise' if strict else 'offline')
            if historical:
                # The importing process is not the original training machine or environment.
                settings.update(terminal={'proxy_type': 'none'},
                                probe=dict(monitor=False, hardware=False, runtime=False, git=False, requirements=False))
            kwargs = dict(project=project, workspace=workspace, name=self.metadata['name'],
                          config=config, log_dir=str(self.directory / 'swanlab'), mode=mode,
                          id=self.metadata['id'], resume='allow', public=False,
                          tags=['historical-import'] if historical else ['training'],
                          settings=swanlab.Settings(**settings))
            try:
                self.run = swanlab.init(**kwargs)
            except Exception:
                if strict or mode != 'online':
                    raise
                warnings.warn('SwanLab online initialization failed; logging offline. '
                              'Use swanlab sync on this run directory after reconnecting.', RuntimeWarning)
                kwargs['mode'] = 'offline'
                self.run = swanlab.init(**kwargs)
            self.mode = self.run.mode
            if strict and mode == 'online' and self.mode != 'online':
                raise RuntimeError('Historical upload did not establish an online SwanLab run')
            self.metadata.update(mode=self.mode, url=self.run.url if self.mode == 'online' else None)
            _write_json(self.metadata_path, self.metadata)
            print(f"SwanLab ({self.mode}): {self.metadata.get('url') or self.directory / 'swanlab'}", flush=True)
        except Exception:
            if strict:
                raise
            warnings.warn('SwanLab unavailable; CSV and swanlab_metrics.jsonl remain local. '
                          'Use tools/upload_swanlab.py to upload this run later.', RuntimeWarning)
            self.run = None
            self.metadata.update(mode='local-fallback', url=None)
            _write_json(self.metadata_path, self.metadata)

    def log(self, metrics, *, step):
        if self.mode == 'disabled':
            return
        data = {key: float(value) for key, value in metrics.items() if math.isfinite(float(value))}
        if not data:
            return
        with (self.directory / 'swanlab_metrics.jsonl').open('a') as f:
            f.write(json.dumps({'step': int(step), 'metrics': data}, allow_nan=False) + '\n')
        if self.run is not None:
            try:
                self.run.log(data, step=int(step))
            except Exception:
                if self.strict:
                    raise
                warnings.warn('SwanLab metric logging failed; the original values remain in local logs.', RuntimeWarning)

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                if self.strict:
                    raise
                warnings.warn('SwanLab final sync failed; local logs are preserved for later upload.', RuntimeWarning)


def upload_history(directory, *, project='blinkmimic', workspace=None, name=None, model_xml=None):
    """Idempotently upload a finished run; never label offline recording as cloud success."""
    directory = Path(directory)
    config = json.loads((directory / 'args.json').read_text())
    sources = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
               for name in ('args.json', 'train_log.csv', 'stdout.log') if (directory / name).exists()}
    if model_xml:
        model_xml = Path(model_xml)
        config['historical_model_source'] = dict(path=str(model_xml), sha256=hashlib.sha256(model_xml.read_bytes()).hexdigest())
        config['joint_position_limits'] = {j.attrib['name']: list(map(float, j.attrib['range'].split()))
                                           for j in ET.parse(model_xml).iter('joint')
                                           if 'name' in j.attrib and 'range' in j.attrib}
        sources['model_xml'] = config['historical_model_source']['sha256']
    metadata_path = directory / 'swanlab_run.json'
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if model_xml is None and 'model_xml' in previous.get('history_sources', {}):
            sources['model_xml'] = previous['history_sources']['model_xml']
        if (previous.get('history_upload_complete') and previous.get('history_sources') == sources
                and previous.get('project') == project and previous.get('workspace') == workspace):
            print(f"Already uploaded: {previous['url']}", flush=True)
            return previous
    records = list(history_records(directory))
    if not records:
        raise ValueError(f'No training metrics in {directory}')
    config['historical_import'] = True
    tracker = SwanLabTracker(directory, config, project=project, workspace=workspace, name=name,
                            historical=True, strict=True)
    for step, metrics in records:
        tracker.log(metrics, step=step)
    tracker.finish()
    tracker.metadata.update(history_upload_complete=True, history_sources=sources,
                            history_records=len(records), history_last_step=records[-1][0])
    _write_json(metadata_path, tracker.metadata)
    return tracker.metadata
