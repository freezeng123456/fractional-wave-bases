"""Non-aborting audit: original problem,v6.1 vs v5.1 and strong baselines."""
from __future__ import annotations
import importlib.util as iu,inspect,json,sys,traceback
from pathlib import Path
from time import perf_counter as pc
import numpy as np
from numpy import asarray as arr,cos,cumsum as cs,dot,exp,hypot,linspace as ls,maximum as mx,meshgrid as mg,outer,pi,sin,sqrt,sum as S,zeros as Z,zeros_like as ZL
from numpy.linalg import norm,svd
from scipy.fft import dstn
from scipy.linalg import eigh,eigh_tridiagonal
from scipy.sparse import diags,eye,kron
from scipy.sparse.linalg import splu
def _load(p,nm):
  if not p.exists(): return None,f"missing:{p}"
  try: s=iu.spec_from_file_location(nm,str(p)); m=iu.module_from_spec(s); sys.modules[nm]=m; s.loader.exec_module(m); return m,None
  except Exception as e: return None,f"{type(e).__name__}:{e}"
def _chk(c,nm,cat,thr,act,ok,det):
  c.append({"name":nm,"category":cat,"threshold":thr,"actual":act,"passed":bool(ok),"detail":det})
def _grid(n):
  g=ls(1/(n+1),n/(n+1),n); return mg(g,g,indexing="ij")
def _lap(n,cm=1.0):
  h=1/(n+1); dy=diags([-1.0,2.0,-1.0],[-1,0,1],(n,n),"csc")/(h*h); I=eye(n,format="csc")
  if cm == 1.0: return (kron(I,dy)+kron(dy,I)).tocsc()
  g=ls(h,1-h,n); c=1+(cm-1)*0.5*(1+np.tanh(8*(g-0.5))); cx=0.5*(c[:-1]+c[1:])
  dx=diags([-cx,np.r_[c[0],cx]+np.r_[cx,c[-1]],-cx],[-1,0,1],format="csc")/(h*h)
  return (kron(dx,I)+kron(diags(c,format="csc"),dy)).tocsc()
def _dst(x,n): return dstn(x.reshape(n,n),1,norm="ortho")
def _dst_ex(n,a,u0,v0,T):
  t0=pc(); h=1/(n+1); l1=(4/(h*h))*sin(np.arange(1,n+1)*pi/(2*(n+1)))**2
  lam=l1[:,None]+l1[None,:]; w=lam**(0.5*a); c,s=cos(T*w),sin(T*w); uh,vh=_dst(u0,n),_dst(v0,n)
  return _dst(c*uh+(s/w)*vh,n).ravel(),_dst(-w*s*uh+c*vh,n).ravel(),(pc()-t0)*1e3,lam.ravel(),0.5*float(S(vh**2+(lam**a)*uh**2))
def _eigh_ex(v6,L,a,u0,v0,T):
  t0=pc(); ew,ev=eigh(L.toarray()); ew=mx(ew,1e-14); w=ew**(0.5*a); uh,vh=ev.T@u0,ev.T@v0
  u,v=ev@(cos(T*w)*uh+(sin(T*w)/w)*vh),ev@(-w*sin(T*w)*uh+cos(T*w)*vh); ms=(pc()-t0)*1e3
  fn=getattr(v6,"exact_dense_fractional_wave",None)
  if fn:
    try:
      t1=pc(); r=fn(L,a,u0,v0,T); ms=(pc()-t1)*1e3
      if isinstance(r,tuple) and len(r)>=2: u,v=arr(r[0]).ravel(),arr(r[1]).ravel()
    except Exception: pass
  return u,v,ms,ew,ev,0.5*float(dot(vh,vh)+S((ew**a)*uh**2))
def _lan1(L,x,a,T,m,is_u):
  nrm=float(norm(x))
  if nrm == 0.0: return ZL(x),ZL(x),0
  m=min(m,len(x)); Q=Z((len(x),m)); al,bt=Z(m),Z(max(m-1,0)); q,qp,ke=x/nrm,ZL(x),0
  for j in range(m):
    Q[:,j]=q; ke=j+1; w=L@q-(bt[j-1]*qp if j>0 else 0.0); al[j]=float(dot(q,w)); w -= al[j]*q
    if j>0: w -= Q[:,:j+1]@(Q[:,:j+1].T@w)
    bj=float(norm(w))
    if j<m-1:
      if bj<1e-13: break
      bt[j],qp,q=bj,q,w/bj
  ew,ev=eigh_tridiagonal(al[:ke],bt[:ke-1]) if ke>1 else (al[:1],np.ones((1,1)))
  om=mx(ew,1e-14)**(0.5*a); e1=ev[0,:]*nrm
  cu,cv=(cos(T*om)*e1,-om*sin(T*om)*e1) if is_u else ((sin(T*om)/om)*e1,cos(T*om)*e1)
  return Q[:,:ke]@(ev@cu),Q[:,:ke]@(ev@cv),ke
def _unpack(r,n):
  if isinstance(r,dict): u,v,c,ms=r.get("u"),r.get("v"),r.get("basis_dim",r.get("total_cols",r.get("m"))),r.get("time_ms")
  elif isinstance(r,tuple): u,v,c,ms=r[0],r[1],(r[2] if len(r)>2 and isinstance(r[2],(int,float)) else None),None
  else: u,v,c,ms=getattr(r,"uT",getattr(r,"u",None)),getattr(r,"vT",getattr(r,"v",None)),getattr(r,"peak_basis_cols",getattr(r,"total_cols",getattr(r,"basis_dim",None))),getattr(r,"time_ms",getattr(r,"elapsed_sec",0.0)*1e3 if getattr(r,"elapsed_sec",None) is not None else None)
  f=lambda z: (z[-1] if z.shape[-1]==n else z[:,-1]) if z.ndim==2 else z
  return f(arr(u,float)).ravel(),f(arr(v,float)).ravel(),c,ms
def _run(mod,kind,L,a,u0,v0,T,lo,hi):
  if not mod: return {"error":f"{kind} unavailable"}
  try:
    t0=pc()
    if kind == "v6":
      b=mod.estimate_spd_spectrum_bounds(L); op=mod.RationalFractionalOperator(L,mod.compute_bura_rational_power(a,float(b[0]),float(b[1]),14))
      p=inspect.signature(mod.solve_fractional_wave_epbl).parameters
      r=mod.solve_fractional_wave_epbl(op,u0,v0,T,**{k:v for k,v in (("m_max",80),("tol",1e-6)) if k in p})
      u,v,c,_=_unpack(r,len(u0)); return {"u":u,"v":v,"basis_dim":c,"time_ms":(pc()-t0)*1e3}
    r=mod.solve_fractional_wave_v51(L,u0,v0,a,[T],1e-6,120,lo,hi); ms=(pc()-t0)*1e3
    u,v,c,rms=_unpack(r,len(u0)); return {"u":u,"v":v,"basis_dim":c,"time_ms":float(rms) if rms is not None else ms}
  except Exception as e: return {"error":f"{type(e).__name__}:{e}"}
def _mid(la,Fh,dt):
  nt,m=Fh.shape; U,V=Z((nt+1,m)),Z((nt+1,m)); c1=1+0.25*dt*dt*la
  for k in range(nt):
    fm=0.5*(Fh[k]+Fh[k+1]) if k+1<nt else Fh[k]
    U[k+1]=(U[k]+dt*V[k]+0.5*dt*dt*(fm-0.5*la*U[k]))/c1; V[k+1]=V[k]+dt*(fm-0.5*la*(U[k]+U[k+1]))
  return U,V
def _mid_exact_steps(la,Fh,dt):
  nt,m=Fh.shape[0]-1,Fh.shape[1]; U,V=Z((nt+1,m)),Z((nt+1,m)); c1=1+0.25*dt*dt*la
  for k in range(nt):
    fm=0.5*(Fh[k]+Fh[k+1])
    U[k+1]=(U[k]+dt*V[k]+0.5*dt*dt*(fm-0.5*la*U[k]))/c1; V[k+1]=V[k]+dt*(fm-0.5*la*(U[k]+U[k+1]))
  return U,V
def _ortho_cols(cols,rel_tol=1e-12):
  Q=[]
  for c in cols:
    cn=float(norm(c))
    if cn==0.0: continue
    v=c/cn
    for q in Q: v -= float(dot(q,v))*q
    for q in Q: v -= float(dot(q,v))*q
    vn=float(norm(v))
    if vn>rel_tol: Q.append(v/vn)
  return np.column_stack(Q)
def _lan_op(mv,s,m):
  n=len(s); m=min(m,n); Q=Z((n,m)); al,bt=Z(m),Z(max(m-1,0)); q,qp,ke=s/norm(s),ZL(s),0
  for j in range(m):
    Q[:,j]=q; ke=j+1; wr=mv(q); wn=float(norm(wr)); w=wr-(bt[j-1]*qp if j>0 else 0.0)
    al[j]=float(dot(q,w)); w -= al[j]*q
    if j>0: w -= Q[:,:j+1]@(Q[:,:j+1].T@w); w -= Q[:,:j+1]@(Q[:,:j+1].T@w)
    bj=float(norm(w))
    if j<m-1:
      if bj<=1e-11*max(wn,1.0): break
      bt[j],qp,q=bj,q,w/bj
  ew,ev=eigh_tridiagonal(al[:ke],bt[:ke-1]) if ke>1 else (al[:1],np.ones((1,1)))
  return Q[:,:ke],mx(ew,1e-14),ev
def _pref_err(Ur,Vr,Qh,Uh_r,Vh_r,la):
  eu,ev=Ur@Qh.T-Uh_r,Vr@Qh.T-Vh_r
  ee,er=0.5*S(ev**2+(eu**2)*la[None,:],1),0.5*S(Vh_r**2+(Uh_r**2)*la[None,:],1)
  return float(np.max(sqrt(cs(ee[1:])/mx(cs(er[1:]),1e-30))))
def _multi_alpha_forced(nm,L,n,T,use_dst,v6,checks):
  X,Y=_grid(n); s1=(sin(pi*X)*sin(pi*Y)+0.5*sin(2*pi*X)*sin(pi*Y)).ravel(); s1 /= norm(s1)
  s2=exp(-35*((X-0.35)**2+(Y-0.65)**2)).ravel(); s2 /= norm(s2)
  nt=64; dt=T/nt; t=ls(0.0,T,nt+1); forcings=[("harm",sin(2*pi*t),s1),("pulse",exp(-40*(t-0.4*T)**2),s2)]
  alphas=[1.2,1.4,1.6,1.8]; t_r=pc()
  if use_dst:
    h=1/(n+1); l1=(4/(h*h))*sin(np.arange(1,n+1)*pi/(2*(n+1)))**2; ew=(l1[:,None]+l1[None,:]).ravel()
    to_sp=lambda M: np.column_stack([_dst(M[:,j],n).ravel() for j in range(M.shape[1])])
    sh={fnm:_dst(s,n).ravel() for fnm,_,s in forcings}; rnm="exact_dst"
  else:
    ew,ev=eigh(L.toarray()); ew=mx(ew,1e-14); to_sp=lambda M: ev.T@M
    sh={fnm:ev.T@s for fnm,_,s in forcings}; rnm="exact_eigh"
  refs={(a,fnm):_mid_exact_steps(ew**a,outer(g,sh[fnm]),dt) for a in alphas for fnm,g,_ in forcings}
  ref_ms=(pc()-t_r)*1e3
  lo,hi=v6.estimate_spd_spectrum_bounds(L) if v6 else (1.0,float(np.max(np.abs(L).sum(axis=1))))
  I=eye(L.shape[0],format="csc"); shifts=np.geomspace(lo,hi,12)
  t0=pc(); rcols=[s1,s2]
  for sig in shifts:
    lu=splu((L+float(sig)*I).tocsc())
    for s in (s1,s2):
      v=s.copy()
      for _ in range(2): v=lu.solve(v); vn=float(norm(v)); v=v/vn if vn>0 else v; rcols.append(v)
  Vr=_ortho_cols(rcols); Lr=Vr.T@(L@Vr); Lr=0.5*(Lr+Lr.T); ewr,evr=eigh(Lr); ewr=mx(ewr,1e-14); Qr=Vr@evr; s_rat=(pc()-t0)*1e3
  t1=pc(); q_rat={(a,fnm):_mid_exact_steps(ewr**a,outer(g,Qr.T@s),dt) for a in alphas for fnm,g,s in forcings}; q_rat_ms=(pc()-t1)*1e3
  Qrh=to_sp(Qr); er_rat={f"a{a}_{fnm}":_pref_err(*q_rat[(a,fnm)],Qrh,*refs[(a,fnm)],ew**a) for a in alphas for fnm,_,_ in forcings}
  t0=pc(); pcols=[]
  for s in (s1,s2):
    v=s.copy()
    for q in pcols: v -= float(dot(q,v))*q
    vn=float(norm(v))
    if vn>1e-12: v=v/vn; pcols.append(v)
    for _ in range(47):
      w=L@v; wn=float(norm(w))
      if wn==0.0: break
      for q in pcols: w -= float(dot(q,w))*q
      for q in pcols: w -= float(dot(q,w))*q
      nrm=float(norm(w))
      if nrm<=1e-11*wn: break
      v=w/nrm; pcols.append(v)
  Vp=np.column_stack(pcols); Lp=Vp.T@(L@Vp); Lp=0.5*(Lp+Lp.T); ewp,evp=eigh(Lp); ewp=mx(ewp,1e-14); Qp=Vp@evp; s_poly=(pc()-t0)*1e3
  t1=pc(); q_poly={(a,fnm):_mid_exact_steps(ewp**a,outer(g,Qp.T@s),dt) for a in alphas for fnm,g,s in forcings}; q_poly_ms=(pc()-t1)*1e3
  Qph=to_sp(Qp); er_poly={f"a{a}_{fnm}":_pref_err(*q_poly[(a,fnm)],Qph,*refs[(a,fnm)],ew**a) for a in alphas for fnm,_,_ in forcings}
  t0=pc(); po_p_cols,po_p_res=0,[]
  for a in alphas:
    for fnm,g,s in forcings:
      Qk,ewk,evk=_lan_op(lambda x: L@x,s,48); po_p_cols += Qk.shape[1]; Qe=Qk@evk
      Ur,Vr_=_mid_exact_steps(ewk**a,outer(g,Qe.T@s),dt); po_p_res.append((a,fnm,Qe,Ur,Vr_))
  po_p_ms=(pc()-t0)*1e3; er_pop={f"a{a}_{fnm}":_pref_err(Ur,Vr_,to_sp(Qe),*refs[(a,fnm)],ew**a) for a,fnm,Qe,Ur,Vr_ in po_p_res}
  po_bura={"error":"v6 unavailable"}
  if v6:
    t0=pc(); po_b_cols,po_b_res=0,[]
    for a in alphas:
      op=v6.RationalFractionalOperator(L,v6.compute_bura_rational_power(a,float(lo),float(hi),12))
      mv=lambda x,o=op: o.matvec(o.matvec(x))
      for fnm,g,s in forcings:
        Qk,ewk,evk=_lan_op(mv,s,24); po_b_cols += Qk.shape[1]; Qe=Qk@evk
        Ur,Vr_=_mid_exact_steps(ewk,outer(g,Qe.T@s),dt); po_b_res.append((a,fnm,Qe,Ur,Vr_))
    po_b_ms=(pc()-t0)*1e3; er_pob={f"a{a}_{fnm}":_pref_err(Ur,Vr_,to_sp(Qe),*refs[(a,fnm)],ew**a) for a,fnm,Qe,Ur,Vr_ in po_b_res}
    po_bura={"total_cols":po_b_cols,"total_ms":round(po_b_ms,3),"worst_prefix_err":max(er_pob.values())}
  w_rat,w_poly,w_pop=max(er_rat.values()),max(er_poly.values()),max(er_pop.values())
  _chk(checks,f"{nm}_multi_alpha_shared_rat_acc","original_problem","worst prefix err<=1e-2",round(w_rat,6),w_rat<=1e-2,f"cols={Vr.shape[1]},total={s_rat+q_rat_ms:.2f}ms")
  _chk(checks,f"{nm}_multi_alpha_shared_vs_per_order","original_problem","err<=per_order & cols<per_order",{"shared_err":round(w_rat,6),"per_order_err":round(w_pop,6),"shared_cols":Vr.shape[1],"per_order_cols":po_p_cols},w_rat<=w_pop and Vr.shape[1]<po_p_cols,f"{Vr.shape[1]} vs {po_p_cols} cols, {w_rat:.2e} vs {w_pop:.2e}")
  return {"matrix":nm,"dof":L.shape[0],"T":T,"nt":nt,"alphas":alphas,"forcings":["harm","pulse"],"num_queries":len(alphas)*len(forcings),"ref_method":rnm,"ref_time_ms":round(ref_ms,3),"methods":{"shared_rational_krylov":{"basis_cols":int(Vr.shape[1]),"setup_ms":round(s_rat,3),"query_ms":round(q_rat_ms,3),"total_ms":round(s_rat+q_rat_ms,3),"worst_prefix_err":w_rat,"query_errors":er_rat},"shared_poly_krylov_m48":{"basis_cols":int(Vp.shape[1]),"setup_ms":round(s_poly,3),"query_ms":round(q_poly_ms,3),"total_ms":round(s_poly+q_poly_ms,3),"worst_prefix_err":w_poly},"per_order_poly_krylov_m48":{"total_cols":int(po_p_cols),"total_ms":round(po_p_ms,3),"worst_prefix_err":w_pop},"per_order_bura_krylov_m24":po_bura,"v6.1_frozen":{"supported":False,"reason":"single-alpha homogeneous IVP only"}}}
def _orig(v6,checks):
  hf=hma=False; rsn="v6 unavailable"
  if v6:
    pf=set(inspect.signature(v6.solve_fractional_wave_epbl).parameters) if hasattr(v6,"solve_fractional_wave_epbl") else set()
    po=set(inspect.signature(v6.RationalFractionalOperator.__init__).parameters) if hasattr(v6,"RationalFractionalOperator") else set()
    hf,hma=bool(pf&{"f","forcing","forcing_fn","rhs"}),bool((pf|po)&{"alphas","alpha_list","shared_basis"})
    rsn="v6.1 binds single alpha,homogeneous IVP only; no cross-alpha shared basis or forcing f(t)."
  _chk(checks,"original_problem_alignment","original_problem","multi-alpha shared basis & forcing",{"has_multi_alpha":hma,"has_forcing":hf},hma and hf,rsn)
  n=12; ew,ev=eigh(_lap(n).toarray()); ew=mx(ew,1e-14); X,Y=_grid(n)
  s1=(sin(pi*X)*sin(pi*Y)+0.5*sin(2*pi*X)*sin(pi*Y)).ravel(); s1 /= norm(s1)
  s2=exp(-35*((X-0.35)**2+(Y-0.65)**2)).ravel(); s2 /= norm(s2)
  dt,t=0.5/40,ls(0,0.5,41); Fmap={"harm":outer(sin(2*pi*t),s1),"pulse":outer(exp(-40*(t-0.2)**2),s2)}
  alphas,snaps,refs,t0=[1.2,1.5,1.8],[],{},pc()
  for a in alphas:
    for fnm,F in Fmap.items(): Uh,Vh=_mid(ew**a,F@ev,dt); refs[(a,fnm)]=(Uh,Vh); snaps.append((Uh@ev.T)[::4])
  ref_ms,t1=(pc()-t0)*1e3,pc(); V=svd(np.vstack(snaps).T,full_matrices=False)[0][:,:16]; Vh_b,errs=ev.T@V,{}
  for a in alphas:
    la=ew**a; ewa,eva=eigh(Vh_b.T@(la[:,None]*Vh_b)); ewa=mx(ewa,1e-14); Q,Qh=V@eva,Vh_b@eva
    for fnm,F in Fmap.items():
      Ur,Vr=_mid(ewa,F@Q,dt); Uh_r,Vh_r=refs[(a,fnm)]; eu,eve=Ur@Qh.T-Uh_r,Vr@Qh.T-Vh_r
      ee,er=0.5*S(eve**2+(eu**2)*la[None,:],1),0.5*S(Vh_r**2+(Uh_r**2)*la[None,:],1)
      errs[f"a{a}_{fnm}"]=float(np.max(sqrt(cs(ee[1:])/mx(cs(er[1:]),1e-30))))
  pod_ms,worst=(pc()-t1)*1e3,max(errs.values())
  _chk(checks,"restored_original_pod_shared_basis","original_problem","POD worst prefix err<=1e-2",round(worst,6),worst<=1e-2,f"r=16,ms={pod_ms:.2f}")
  return {"aligned":False,"has_multi_alpha":hma,"has_forcing":hf,"reason":rsn,"pod_shared_basis":{"basis_dim":16,"worst_prefix_err":worst,"query_errors":errs,"pod_time_ms":pod_ms,"ref_time_ms":ref_ms}}
def _eval(nm,L,a,u0,v0,T,v6,v5,ur,vr,rms,e0,efn,rnm,checks):
  H="head_to_head"; rn=float(hypot(norm(ur),norm(vr))); bfn=getattr(v6,"estimate_spd_spectrum_bounds",None)
  lo,hi=(float(bfn(L)[0]),float(bfn(L)[1])) if bfn else (1.0,float(np.max(np.abs(L).sum(axis=1))))
  t0=pc(); u1,v1,k1=_lan1(L,u0,a,T,40,True); u2,v2,k2=_lan1(L,v0,a,T,40,False)
  rmap={"v6.1":_run(v6,"v6",L,a,u0,v0,T,lo,hi),"v5.1":_run(v5,"v5",L,a,u0,v0,T,lo,hi),"lanczos":{"u":u1+u2,"v":v1+v2,"basis_dim":k1+k2,"time_ms":(pc()-t0)*1e3}}
  meth={rnm:{"rel_err":0.0,"energy_drift":0.0,"basis_dim":len(u0),"time_ms":rms}}
  for mn,o in rmap.items():
    meth[mn]={"error":o["error"]} if "error" in o else {"rel_err":float(hypot(norm(o["u"]-ur),norm(o["v"]-vr)))/max(rn,1e-30),"energy_drift":abs(efn(o["u"],o["v"])-e0)/max(e0,1e-30),"basis_dim":o.get("basis_dim"),"time_ms":float(o["time_ms"])}
  m6,m5,ml=meth["v6.1"],meth["v5.1"],meth["lanczos"]
  if "error" in m6: _chk(checks,f"{nm}_v6_runs",H,"v6.1 runs",m6["error"],False,m6["error"])
  else:
    e6,d6,t6=m6["rel_err"],m6["energy_drift"],m6["time_ms"]
    cl=[("acc","<=1e-4",e6,e6<=1e-4,f"vs {rnm}"),("energy","<=1e-4",d6,d6<=1e-4,f"E0={e0:.2e}"),(f"vs_{rnm}_speed",f"<={rnm}",round(t6,3),t6<=rms,f"{t6:.2f} vs {rms:.2f}"),("vs_lanczos_acc","<=1.05*lan",e6,e6<=1.05*ml["rel_err"]+1e-12,f"{e6:.2e} vs {ml['rel_err']:.2e}")]
    if "error" not in m5: cl += [("vs_v5_acc","<=1.05*v5",e6,e6<=1.05*m5["rel_err"]+1e-12,f"{e6:.2e} vs {m5['rel_err']:.2e}"),("vs_v5_speed","<=v5.1",round(t6,3),t6<=m5["time_ms"],f"{t6:.2f} vs {m5['time_ms']:.2f}")]
    for sfx,thr,act,ok,det in cl: _chk(checks,f"{nm}_v6_{sfx}",H,thr,act,ok,det)
  return {"alpha":a,"T":T,"dof":len(u0),"methods":meth}
def _source_reuse_curves(nm,L,n,T,use_dst,v6):
  X,Y=_grid(n); s1=(sin(pi*X)*sin(pi*Y)+0.5*sin(2*pi*X)*sin(pi*Y)).ravel(); s1 /= norm(s1)
  s2=exp(-35*((X-0.35)**2+(Y-0.65)**2)).ravel(); s2 /= norm(s2)
  nt=64; dt=T/nt; t=ls(0.0,T,nt+1); forcings=[("harm",sin(2*pi*t),s1),("pulse",exp(-40*(t-0.4*T)**2),s2)]
  alphas=[1.2,1.4,1.6,1.8]; t_r=pc()
  if use_dst:
    h=1/(n+1); l1=(4/(h*h))*sin(np.arange(1,n+1)*pi/(2*(n+1)))**2; ew=(l1[:,None]+l1[None,:]).ravel()
    to_sp=lambda M: np.column_stack([_dst(M[:,j],n).ravel() for j in range(M.shape[1])])
    sh={fnm:_dst(s,n).ravel() for fnm,_,s in forcings}; rnm="exact_dst"
  else:
    ew,ev=eigh(L.toarray()); ew=mx(ew,1e-14); to_sp=lambda M: ev.T@M
    sh={fnm:ev.T@s for fnm,_,s in forcings}; rnm="exact_eigh"
  refs={(a,fnm):_mid_exact_steps(ew**a,outer(g,sh[fnm]),dt) for a in alphas for fnm,g,_ in forcings}
  ref_ms=(pc()-t_r)*1e3
  lo,hi=v6.estimate_spd_spectrum_bounds(L) if v6 else (1.0,float(np.max(np.abs(L).sum(axis=1))))
  I=eye(L.shape[0],format="csc")
  ps_poly=[]
  for m in (12,24,36,48,64,80,112):
    t0=pc(); bases={}; tot_c=0
    for fnm,_,s in forcings:
      Qk,ewk,evk=_lan_op(lambda x: L@x,s,m); Qe=Qk@evk; bases[fnm]=(Qe,ewk,Qe.T@s); tot_c += Qk.shape[1]
    s_ms=(pc()-t0)*1e3; t1=pc()
    res={(a,fnm):_mid_exact_steps(bases[fnm][1]**a,outer(g,bases[fnm][2]),dt) for a in alphas for fnm,g,_ in forcings}
    q_ms=(pc()-t1)*1e3; spm={fnm:to_sp(bases[fnm][0]) for fnm,_,_ in forcings}
    we=max(_pref_err(*res[(a,fnm)],spm[fnm],*refs[(a,fnm)],ew**a) for a in alphas for fnm,_,_ in forcings)
    ps_poly.append({"m":m,"total_cols":int(tot_c),"setup_ms":round(s_ms,3),"query_ms":round(q_ms,3),"total_ms":round(s_ms+q_ms,3),"worst_prefix_err":we})
  ps_rat,sh_rat=[],[]
  for ns in (4,6,8,12,16):
    shifts=np.geomspace(lo,hi,ns)
    t0=pc(); lus=[splu((L+float(sig)*I).tocsc()) for sig in shifts]; bases={}; tot_c=0
    for fnm,_,s in forcings:
      cols=[s.copy()]
      for lu in lus:
        v=s.copy()
        for _ in range(2): v=lu.solve(v); vn=float(norm(v)); v=v/vn if vn>0 else v; cols.append(v)
      V=_ortho_cols(cols); Lv=V.T@(L@V); Lv=0.5*(Lv+Lv.T); ewv,evv=eigh(Lv); ewv=mx(ewv,1e-14); Qe=V@evv
      bases[fnm]=(Qe,ewv,Qe.T@s); tot_c += V.shape[1]
    s_ms=(pc()-t0)*1e3; t1=pc()
    res={(a,fnm):_mid_exact_steps(bases[fnm][1]**a,outer(g,bases[fnm][2]),dt) for a in alphas for fnm,g,_ in forcings}
    q_ms=(pc()-t1)*1e3; spm={fnm:to_sp(bases[fnm][0]) for fnm,_,_ in forcings}
    we=max(_pref_err(*res[(a,fnm)],spm[fnm],*refs[(a,fnm)],ew**a) for a in alphas for fnm,_,_ in forcings)
    ps_rat.append({"n_shifts":ns,"total_cols":int(tot_c),"setup_ms":round(s_ms,3),"query_ms":round(q_ms,3),"total_ms":round(s_ms+q_ms,3),"worst_prefix_err":we})
    t0=pc(); rcols=[s1,s2]
    for sig in shifts:
      lu=splu((L+float(sig)*I).tocsc())
      for s in (s1,s2):
        v=s.copy()
        for _ in range(2): v=lu.solve(v); vn=float(norm(v)); v=v/vn if vn>0 else v; rcols.append(v)
    Vr=_ortho_cols(rcols); Lr=Vr.T@(L@Vr); Lr=0.5*(Lr+Lr.T); ewr,evr=eigh(Lr); ewr=mx(ewr,1e-14); Qr=Vr@evr; s_ms=(pc()-t0)*1e3
    t1=pc(); res={(a,fnm):_mid_exact_steps(ewr**a,outer(g,Qr.T@s),dt) for a in alphas for fnm,g,s in forcings}; q_ms=(pc()-t1)*1e3
    Qrh=to_sp(Qr); we=max(_pref_err(*res[(a,fnm)],Qrh,*refs[(a,fnm)],ew**a) for a in alphas for fnm,_,_ in forcings)
    sh_rat.append({"n_shifts":ns,"basis_cols":int(Vr.shape[1]),"setup_ms":round(s_ms,3),"query_ms":round(q_ms,3),"total_ms":round(s_ms+q_ms,3),"worst_prefix_err":we})
  return {"matrix":nm,"dof":L.shape[0],"T":T,"nt":nt,"alphas":alphas,"forcings":["harm","pulse"],"num_queries":8,"ref_method":rnm,"ref_time_ms":round(ref_ms,3),"curves":{"per_source_poly_krylov":ps_poly,"per_source_rational_krylov":ps_rat,"shared_rational_krylov":sh_rat}}
def run_audit() -> dict:
  t0,here,checks=pc(),Path(__file__).resolve().parent,[]
  v6,e6=_load(here/"improved_algo.py","v6_algo"); v5,e5=_load(here.parent/"v5_experiments"/"improved_algo.py","v5_algo")
  for nm,err in (("load_v6",e6),("load_v5",e5)):
    if err: _chk(checks,nm,"setup",nm,err,False,err)
  orig,comps=_orig(v6,checks),{}
  try:
    n1=32; L1=_lap(n1); X,Y=_grid(n1); rng=np.random.default_rng(42)
    u_sm,v_sm=(sin(pi*X)*sin(pi*Y)+0.3*sin(2*pi*X)*sin(3*pi*Y)).ravel(),(0.5*sin(pi*X)*sin(2*pi*Y)).ravel()
    for tag,u0,v0 in (("uniform_32x32_smooth",u_sm,v_sm),("uniform_32x32_noise",rng.standard_normal(n1*n1),rng.standard_normal(n1*n1))):
      ur,vr,mr,lr,e0=_dst_ex(n1,1.4,u0,v0,0.50)
      comps[tag]=_eval(tag,L1,1.4,u0,v0,0.50,v6,v5,ur,vr,mr,e0,lambda u,v,lam=lr:0.5*float(dot(v,v)+S((lam**1.4)*(_dst(u,n1).ravel()**2))),"exact_dst",checks)
    n2=20; bfn=getattr(v6,"build_2d_variable_laplacian",None)
    try: L2=bfn(n2,None,10.0) if bfn else _lap(n2,10.0)
    except Exception: L2=_lap(n2,10.0)
    X2,Y2=_grid(n2); u2,v2=(sin(pi*X2)*sin(pi*Y2)).ravel(),Z(n2*n2); ur2,vr2,mr2,ew2,ev2,e02=_eigh_ex(v6,L2,1.5,u2,v2,0.40)
    comps["varcoeff_20x20_c10"]=_eval("varcoeff_20x20_c10",L2,1.5,u2,v2,0.40,v6,v5,ur2,vr2,mr2,e02,lambda u,v:0.5*float(dot(v,v)+S((ew2**1.5)*((ev2.T@u)**2))),"exact_eigh",checks)
    comps["multi_alpha_forced_same_matrix"]={
      "uniform_32x32":_multi_alpha_forced("uniform_32x32",L1,n1,0.50,True,v6,checks),
      "varcoeff_20x20_c10":_multi_alpha_forced("varcoeff_20x20_c10",L2,n2,0.40,False,v6,checks),
    }
    comps["multi_alpha_source_reuse_curves"]={
      "uniform_32x32":_source_reuse_curves("uniform_32x32",L1,n1,0.50,True,v6),
      "varcoeff_20x20_c10":_source_reuse_curves("varcoeff_20x20_c10",L2,n2,0.40,False,v6),
    }
  except Exception: _chk(checks,"audit_runtime","runtime","no exception","exception",False,traceback.format_exc(limit=3))
  p=sum(1 for c in checks if c["passed"]); fl=[c["name"] for c in checks if not c["passed"]]
  return {"repo":"fractional-wave-bases","original_problem_alignment":orig,"comparisons":comps,"checks":checks,"summary":{"total_checks":len(checks),"passed_checks":p,"failed_checks":len(fl),"failed_names":fl},"elapsed_s":round(pc()-t0,4)}
if __name__ == "__main__": print(json.dumps(run_audit(),indent=2))
