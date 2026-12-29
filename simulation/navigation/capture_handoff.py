# Embedded in the approach runtime by replay_handoffs.py.

def capture(s,d,dest):
    m=s.model
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    integration=np.empty(mujoco.mj_stateSize(m,flag))
    mujoco.mj_getState(m,d,integration,flag)
    np.savez_compressed(dest,integration=integration,qpos=d.qpos.copy(),qvel=d.qvel.copy(),time=d.time,
        eq_active=d.eq_active.copy(),actuator_gainprm=m.actuator_gainprm.copy(),actuator_biasprm=m.actuator_biasprm.copy(),
        actuator_ctrllimited=m.actuator_ctrllimited.copy(),niter=m.opt.noslip_iterations,
        sole_solref=m.geom_solref[s.sole_geoms].copy(),impratio=m.opt.impratio,
        disableflags=m.opt.disableflags,enableflags=m.opt.enableflags,
        no_slip=s.no_slip,approach_noslip_iterations=s.approach_noslip_iterations)
