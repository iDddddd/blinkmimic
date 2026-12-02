"""Frozen forward-teacher reward profile, compatible with differentiable WM rollouts.

The Actor and critic architecture remain BlinkMimic's. Only this task opts into
waist anchoring, tighter tracking, knees/height rewards and self-contact cost.
"""
from dataclasses import replace
import torch
from .motion import CONTROL_DT
from .rotations import mm3, mv3, rot_angle_sq, yaw_mat

PROFILE = 'forward_nominal_v1'


def self_collision_sensor():
    from mjlab.sensor import ContactSensorCfg, ContactMatch
    return ContactSensorCfg(name='self_collision',
        primary=ContactMatch(mode='subtree',pattern='pelvis',entity='robot'),
        secondary=ContactMatch(mode='subtree',pattern='pelvis',entity='robot'),
        fields=('found','force'),reduce='none',num_slots=1,history_length=4)


def self_collision_cost(force_history):
    """Exactly the teacher's four-substep count, threshold strictly >10 N."""
    return (force_history.norm(dim=-1) > 10.).any(dim=1).sum(dim=-1).float()


def collision_reward(count):
    return -10. * CONTROL_DT * count


class ForwardTracking:
    def __init__(self, kin, motion):
        self.kin, self.motion = kin, motion
        self.anchor = kin.tracked_bodies.index('waist_yaw_link')
        self.knees = torch.tensor([kin.joint_names.index(n) for n in ('left_knee_joint','right_knee_joint')], device=kin.device)
        self.ends = torch.tensor([kin.tracked_bodies.index(n) for n in
                     ('left_ankle_roll_link','right_ankle_roll_link','left_wrist_roll_link','right_wrist_roll_link')], device=kin.device)

    def config(self, cfg):
        return replace(cfg,body_pos_std=.08,body_ori_std=.3,w_joint_limit=-10.,soft_limit_factor=1.)

    def geometry(self, S, f, previous_S=None):
        m=self.motion
        bp,bR,bv,bw=self.kin.forward(*S)
        ap,aR=bp[...,self.anchor,:], bR[...,self.anchor,:,:]
        rp,rR=m.body_p[f][...,self.anchor,:],m.body_R[f][...,self.anchor,:,:]
        # ManagerBasedRlEnv evaluates before advancing its command: the target
        # is the pre-transition reference, reanchored using pre-transition FK.
        if previous_S is None:
            align_p,align_R=ap,aR
        else:
            prev_p,prev_R,_,_=self.kin.forward(*previous_S)
            align_p,align_R=prev_p[...,self.anchor,:],prev_R[...,self.anchor,:,:]
        dR=yaw_mat(mm3(align_R,rR.transpose(-1,-2)))
        p0=torch.cat((align_p[...,:2],rp[...,2:3]),-1)
        ref=p0.unsqueeze(-2)+mv3(dR.unsqueeze(-3),m.body_p[f]-rp.unsqueeze(-2))
        ori=mm3(dR.unsqueeze(-3),m.body_R[f])
        return bp,bR,bv,bw,ap,aR,rp,rR,ref,ori

    def reward(self, mdp, S, f, a, a_prev, terms=False, previous_S=None):
        c,m=mdp.cfg,self.motion
        # MDP convention supplies the post-transition frame; this profile tracks f-1.
        f=(f-1).clamp_min(0)
        bp,bR,bv,bw,ap,aR,rp,rR,ref,ori=self.geometry(S,f,previous_S)
        errors={
            'e_body_pos':(ref-bp).square().sum(-1).mean(-1),
            'e_body_ori':rot_angle_sq(ori,bR).mean(-1),
            'e_root_pos':(rp-ap).square().sum(-1),
        }
        positives={
            'motion_body_pos':torch.exp(-errors['e_body_pos']/c.body_pos_std**2),
            'motion_body_ori':torch.exp(-errors['e_body_ori']/c.body_ori_std**2),
            'motion_body_lin_vel':torch.exp(-(m.body_v[f]-bv).square().sum(-1).mean(-1)/c.body_linvel_std**2),
            'motion_body_ang_vel':torch.exp(-(m.body_w[f]-bw).square().sum(-1).mean(-1)/c.body_angvel_std**2),
            'motion_global_anchor_pos':.5*torch.exp(-errors['e_root_pos']/c.root_pos_std**2),
            'motion_global_anchor_ori':.5*torch.exp(-rot_angle_sq(rR,aR)/c.root_ori_std**2),
            'reference_knees':torch.exp(-(S[4][...,self.knees]-m.q[f][...,self.knees]).square().mean(-1)/.15**2),
            'reference_pelvis_height':torch.exp(-(S[0][...,2]-m.root_p[f][...,2]).square()/.025**2),
        }
        track=sum(positives.values())
        rate=(a-a_prev).square().sum(-1)
        limit=(torch.relu(S[4]-mdp.soft_hi)+torch.relu(mdp.soft_lo-S[4])).sum(-1)
        reward=CONTROL_DT*(track+c.w_action_rate*rate+c.w_joint_limit*limit)
        if terms:
            return reward,dict(track=track*CONTROL_DT,action_rate=rate,joint_limit=limit,**errors,**positives)
        return reward

    def termination_errors(self,S,f,previous_S=None):
        f=(f-1).clamp_min(0)
        bp,_,_,_,ap,aR,rp,rR,ref,_=self.geometry(S,f,previous_S)
        return torch.stack(((ap[...,2]-rp[...,2]).abs(),
                            (aR[...,2,2]-rR[...,2,2]).abs(),
                            (ref[...,self.ends,2]-bp[...,self.ends,2]).abs().amax(-1)),-1)

    def termination(self,S,f,previous_S=None):
        e=self.termination_errors(S,f,previous_S)
        return (e[...,0]>.25)|(e[...,1]>.8)|(e[...,2]>.25)

    def soft_termination(self,S,f,tz,tt,previous_S=None):
        e=self.termination_errors(S,f,previous_S)
        return 1-((1-torch.sigmoid((e[...,0]-.25)/tz))
                  *(1-torch.sigmoid((e[...,1]-.8)/tt))
                  *(1-torch.sigmoid((e[...,2]-.25)/tz)))
