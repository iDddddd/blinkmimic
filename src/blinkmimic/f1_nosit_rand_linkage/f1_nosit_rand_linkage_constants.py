"""All non-sitting references, retaining the randomized forward control profile."""
from dataclasses import replace

from blinkmimic.f1.f1_constants import REPO
from blinkmimic.f1_forward_rand_linkage.f1_forward_rand_linkage_constants import SPEC as BASE

SPEC = replace(BASE, name='f1_nosit_rand_linkage',
    motion_dir=str(REPO / 'data/motions/f1_npz_nosit'), motion_glob='*.npz')
