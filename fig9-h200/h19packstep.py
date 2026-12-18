"""Internal W41 step packaging. Keep all native scheduler and feedback calls."""
def enable():
    from astermind.engine.compute import hybrid_session as mod
    from astermind.engine.compute.native_cell_storage import _single_decode
    oldplan=mod.ScheduleStep
    oldstep=mod.BackendStep
    oldrow=mod.ScheduledRequest
    template=None
    def row(rid,phase,inputs,outputs,*,computed_tokens,recomputed_tokens,resumed_from_preemption,content_prefix_hit_tokens,raw_model_output_tokens):
        if (phase=='decode' and not inputs and outputs==1 and raw_model_output_tokens==1 and not recomputed_tokens
            and not resumed_from_preemption and not content_prefix_hit_tokens):
            return _single_decode(rid,computed_tokens)
        return oldrow(rid,phase,inputs,outputs,computed_tokens=computed_tokens,recomputed_tokens=recomputed_tokens,
            resumed_from_preemption=resumed_from_preemption,content_prefix_hit_tokens=content_prefix_hit_tokens,raw_model_output_tokens=raw_model_output_tokens)
    def pack(plan,events,generated,**metadata):
        nonlocal template
        if (not metadata and not events and not plan.finished_request_ids and not plan.preempted_request_ids and
            len(plan.requests)==len(generated) and all(q.phase=='decode' and q.scheduled_tokens==1 and
            q.raw_model_output_tokens==generated.get(q.request_id)==1 and not q.resumed_from_preemption
            and not q.recomputed_tokens and not q.content_prefix_hit_tokens for q in plan.requests)):
            if template is None:
                v=oldstep(plan,events,generated)
                template=vars(v).copy()
                template.pop('schedule');template.pop('generated_tokens')
                return v
            out=object.__new__(oldstep)
            object.__setattr__(out,'__dict__',dict(template,schedule=plan,generated_tokens=generated))
            if plan.step_id.endswith('000'):assert vars(out)==vars(oldstep(plan,events,generated))
            return out
        return oldstep(plan,events,generated,**metadata)
    mod.ScheduledRequest=row
    mod.BackendStep=pack
