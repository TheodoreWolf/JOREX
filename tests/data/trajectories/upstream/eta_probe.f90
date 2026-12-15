program check_eta
  use phys_module
  use mod_plasma_functions
  implicit none
  real*8 :: v, vp, vm, t, n, dtemp, ddens, step, l
  real*8 :: dl, d2l, dlp, d2eta
  t_0=1.d-6
  lnA_center=1.d0
  t_min=1.d-20
  eta_coul_log_dep=.true.
  eta_T_dependent=.true.
  central_density=.001d0
  t=3.d-7
  n=1.2d0
  call probe(t_0,1.d0,v)
  lnA_center=l
  call probe(t,n,v)
  write(*,*) 'core, log, eta',lnA_center,l,v
  write(*,*) 'slopes in module',dtemp,ddens
  write(*,*) 'curvature log, eta',d2l,d2eta
  step=1.d-5
  call probe(t*(1+step),n,vp)
  dlp=dl
  call probe(t*(1-step),n,vm)
  write(*,*) 'log curvature FD',(dlp-dl)/(2*step*t)
  write(*,*) 'eta curvature FD',((vp-v)+(vm-v))/(step*t)**2
  write(*,*) 'temperature FD',(vp-vm)/(2*step*t)
  call probe(t,n*(1+step),vp)
  call probe(t,n*(1-step),vm)
  write(*,*) 'density FD',(vp-vm)/(2*step*n)
  central_density=1.d0
  call probe(t_0,1.d0,v)
  lnA_center=l
  call probe(2.08d-7,1.d0,v)
  write(*,*) 'cold case, core, log, eta',lnA_center,l,v
contains
  subroutine probe(tv,nv,value)
    real*8, intent(in) :: tv,nv
    real*8, intent(out) :: value
    real*8 :: dr
    call coulomb_log_ei(tv,tv,nv,nv,0.d0,0.d0,0.d0,l,dalpha_e_dT=0.d0,dlnA_dT=dl,dlnA_dr0=dr, &
                        d2lnA_dT2=d2l)
    call resistivity(1.d-6,tv,tv,1.d99,t_0,1.d0,l,value,deta_dT=dtemp,deta_dr0=ddens,d2eta_d2T=d2eta, &
                     dlnA_dT=dl,dlnA_dr0=dr, &
                        d2lnA_dT2=d2l)
  end subroutine probe
end program
