"""Cold audit for the late north-wall branch and its full archived prefix."""

from unittest.mock import patch

import numpy as np

import memory_weighted_north_wall_12100_approach_steer as entry


core,require,base_audit=entry.core,entry.require,entry.base_audit
DECISION,HOLD,FORK,RESUME=entry.DECISION,entry.HOLD,entry.FORK,entry.RESUME


def audit_commands(trace,context,actor,torch,fork,resume,guard):
    packets,actions,starts,digests=(trace[k] for k in ("packets","actions","starts","digests"))
    count=len(actions)
    require(packets.shape==(count,120) and packets.dtype==np.float32 and np.isfinite(packets).all()
            and actions.shape==(count,2) and actions.dtype==np.float32 and np.isfinite(actions).all()
            and np.abs(actions).max(initial=0)<=1 and core.same(starts,np.arange(count,dtype=np.int64)*HOLD)
            and digests.ndim==2 and digests.shape[1]==32 and digests.dtype==np.uint8,"cold_trace_shape")
    require(core.same(packets[1:,117:119],actions[:-1])
            and (packets[1:,119]==np.float32(1.)).all(),"cold_actual_previous")
    source,snapshot=context["source"],context["snapshot"]
    original=source["trace"]
    n=min(DECISION,count)
    prefix_digests=min(DECISION,len(digests))
    require(core.same(packets[:min(DECISION+1,count)],original["packets"][:min(DECISION+1,count)])
            and core.same(actions[:n],original["actions"][:n])
            and core.same(digests[:prefix_digests],original["digests"][:prefix_digests]),"cold_long_prefix")
    if fork is not None:
        entry.check_fork(fork,source,snapshot)
        require(core.same(fork["executed_command"],context["command"])
                and entry.digest(fork["executed_command"])==context["command_sha256"],"cold_locked_command")
    if count>DECISION:
        require(fork is not None and core.same(actions[DECISION],context["command"]),"cold_fork_dispatch")
    if count>DECISION+1:
        require(resume is not None and core.same(packets[DECISION+1],resume["packet"])
                and core.same(actions[DECISION+1],resume["autonomous_command"]),"cold_resume_dispatch")
    all_packets=packets
    if count==DECISION and fork is not None:
        all_packets=np.vstack((packets,fork["packet"]))
    if count==DECISION+1 and resume is not None:
        all_packets=np.vstack((packets,resume["packet"]))

    hidden=None
    with torch.inference_mode():
        for i,packet in enumerate(all_packets):
            guard()
            before=None if hidden is None else hidden.numpy().copy()
            normalized=actor.normalized(torch.from_numpy(packet[None]))
            encoded,hidden=actor.core(actor.encoder(normalized)[None],hidden)
            proposal=actor.location(encoded[0],normalized)[0].numpy().clip(-1,1).astype(np.float32)
            if i==8:
                ref=source["first"]
                require(core.same(before,ref["hidden_before"]) and core.same(hidden.numpy(),ref["hidden"])
                        and core.same(proposal,ref["original_command"])
                        and core.same(actions[i],ref["executed_command"]),"cold_historical_intervention")
                continue
            if i==9:
                ref=source["handback"]
                require(core.same(before,ref["hidden_before"]) and core.same(hidden.numpy(),ref["hidden"])
                        and core.same(proposal,ref["autonomous_command"]),"cold_historical_handback")
            if i==DECISION:
                require(core.same(packet,fork["packet"]) and core.same(before,fork["hidden_before"])
                        and core.same(hidden.numpy(),fork["hidden"]) and core.same(fork["hidden"],snapshot["hidden"])
                        and core.same(proposal,fork["original_command"])
                        and core.same(proposal,snapshot["old_command"]),"cold_fork_policy")
                continue
            if i==DECISION+1:
                integral=resume["integration"]
                require(core.same(before,resume["hidden_before"]) and core.same(before,snapshot["hidden"])
                        and core.same(hidden.numpy(),resume["hidden"]) and core.same(proposal,resume["autonomous_command"])
                        and core.same(resume["previous"],context["command"])
                        and core.same(packet[117:],np.r_[context["command"],np.float32(1.)])
                        and resume["previous_count"].item()==HOLD and integral.shape==(203,)
                        and np.isfinite(integral).all() and integral[0]==resume["clock_s"].item()
                        and abs(integral[0]-RESUME*.002)<1e-8,"cold_resume_policy")
                if context["arm"]==1:
                    require(core.same(packet,original["packets"][i]) and core.same(digests[i-1],original["digests"][i-1]),
                            "cold_reference_handback")
            if i<count:
                require(core.same(proposal,actions[i]),f"cold_frozen_proposal:{i}")


def matched_sections(auth,role,poses):
    out={}
    for x in (1.17,.55,.24):
        at=np.flatnonzero((poses[:-1,0]>x)&(poses[1:,0]<=x))
        out[f"{x:.2f}"]=None
        if len(at):
            i=int(at[0])
            fraction=(poses[i,0]-x)/(poses[i,0]-poses[i+1,0])
            pose=poses[i]+fraction*(poses[i+1]-poses[i])
            step=i+1+fraction
            result=base_audit.geometry.north_wall(auth,role,np.asarray([[step,step*.002,*pose]]))
            out[f"{x:.2f}"]=dict(step=round(step,8),y_m=round(float(pose[1]),8),
                                  conservative_tip_margin_m=result["north_tip_clearance_lower_m"])
    return out


def audit_pair(auth,root,contexts,role,logic,guard):
    _,actor,_=core.load_models(logic,auth)
    arms=[]
    with patch.multiple(base_audit,DECISION=DECISION,FORK=FORK,RESUME=RESUME,audit_commands=audit_commands), patch.object(
            entry.base,"check_fork",lambda state,source,arm,snapshot: None):
        # The specialized command audit already validates the late fork.
        for context in contexts:
            result=base_audit.audit_arm(auth,role,root,context,logic,actor,guard)
            folder=entry.RUN/context["id"]
            if result["physics"] and result["progress"] is not None:
                poses=entry.pair.load_npz(folder/"physics.npz")["poses"].T
                result["progress"]["matched_sections"]=matched_sections(auth,role,poses)
            if context["arm"]==1:
                match=False
                if result["outcome"]=="collision" and result["physics"]==entry.ORIGINAL_TERMINAL:
                    episode=entry.pair.load_npz(folder/"episode.npz")
                    trace=entry.pair.load_npz(folder/"commands.npz")
                    old=context["source"]["episode"]
                    match=(core.same(trace["digests"],context["source"]["trace"]["digests"])
                           and all(core.same(episode[k],old[k]) for k in
                                   ("states","actions","native_counts","end_flags","final_native_integration")))
                result["nominal_archive_match"]=match
            arms.append(result)
    charged=sum(row["physics"] for row in arms)
    require(charged<=auth["max_physics"] and sum(row["attempted"] for row in arms)<=auth["max_native"],"pair_budget")
    interpretation="incomplete_pair"
    if arms[0]["nominal_archive_match"] and arms[1]["outcome"] in ("arrival","collision","timeout"):
        interpretation="rescued" if arms[1]["outcome"]=="arrival" else "not_rescued"
    return dict(state="NORTH_APPROACH_AUDITED",arms=arms,interpretation=interpretation,
                native_physics_steps=charged,optimizer_steps=0)
