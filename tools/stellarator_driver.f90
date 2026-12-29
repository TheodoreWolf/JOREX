#ifndef DRIVER
! Minimal configuration modules for JOREK's unmodified Model 183 equation trees.
module mod_parameters
  implicit none
  integer, parameter :: n_var=7, n_order=3, var_psi=1, var_phi=2, var_zj=3, var_w=4
  integer, parameter :: var_rho=5, var_T=6, var_vpar=7, var_Ti=0, var_Te=0
  logical, parameter :: with_vpar=.true., with_TiTe=.false.
end module

module data_structure
  integer, parameter :: nbthreads=1
end module

module phys_module
  implicit none
  real(8) :: time_evol_zeta, time_evol_theta, gamma, tstep, visco_num, visco_par
  real(8) :: visco_par_par, visco_par_num, eta_num, D_perp_num=0, zk_perp_num
  real(8) :: eta, eta_ohmic, nu_phi_source=0
end module

#endif
#ifdef DRIVER
module capture
  use mod_equations
  use phys_module
  implicit none
  ! Every leaf is evaluated for the five test and five trial jets at once.
  real(8) :: eq(5,5,52,0:2,0:2,0:2)
contains
  recursive function evaluate(e) result(a)
    type(algexpr), intent(in) :: e
    real(8) :: a(5,5), b(5,5)
    if (e%basic) then
      a=eq(:,:,e%var,e%dx,e%dy,e%dp)
    else if (associated(e%operand1)) then
      a=evaluate(e%operand1)
      b=evaluate(e%operand2)
      select case(e%oprtr)
      case('+')
        a=a+b
      case('-')
        a=a-b
      case('*')
        a=a*b
      case('/')
        a=a/b
      case default
        error stop 'unknown operation'
      end select
    else
      a=0
    end if
    a=e%factor*a+e%add
  end function

  subroutine jet(k,u)
    integer :: k
    real(8) :: u(5)
    ! At R=1, set the independent second derivative so Lap(u) is u(5).
    eq(:,:,k,0,0,0)=u(1)
    eq(:,:,k,1,0,0)=u(2)
    eq(:,:,k,0,1,0)=u(3)
    eq(:,:,k,0,0,1)=u(4)
    eq(:,:,k,0,2,0)=u(5)-u(2)
  end subroutine

  subroutine system183(n,q,prev,vac,grad,ref,p,mat,rhs) bind(C)
    integer, value :: n
    real(8), intent(in) :: q(7,5,n),prev(7,5,n),vac(3,n),grad(3,n),ref(2,5,n),p(17)
    real(8), intent(out) :: mat(7,5,7,5,n),rhs(7,5,n)
    real(8) :: tmp(5,5),b(3),g(3),b2
    integer :: i,j,k
    real(8), save :: previous(17)=-1
    gamma=p(1); eta=p(2); eta_ohmic=p(3)
    visco_par=p(9); visco_par_par=p(10); eta_num=p(11)
    visco_num=p(12); visco_par_num=p(13); zk_perp_num=p(14)
    tstep=p(15); time_evol_theta=p(16); time_evol_zeta=p(17)
    if (any(previous /= p)) call init_equations()
    previous=p
    eq=0
    eq(:,:,var_R,0,0,0)=1
    eq(:,:,var_R,1,0,0)=1
    eq(:,1,var_v,0,0,0)=1
    eq(:,2,var_v,1,0,0)=1
    eq(:,3,var_v,0,1,0)=1
    eq(:,4,var_v,0,0,1)=1
    eq(:,5,var_v,0,2,0)=1
    eq(:,2,var_v,0,2,0)=-1
    eq(1,:,var_varStar,0,0,0)=1
    eq(2,:,var_varStar,1,0,0)=1
    eq(3,:,var_varStar,0,1,0)=1
    eq(4,:,var_varStar,0,0,1)=1
    eq(5,:,var_varStar,0,2,0)=1
    eq(2,:,var_varStar,0,2,0)=-1
    eq(:,:,var_eta,0,0,0)=eta
    eq(:,:,var_visco,0,0,0)=p(4)
    eq(:,:,var_d_perp,0,0,0)=p(5)
    eq(:,:,var_d_par,0,0,0)=p(6)
    eq(:,:,var_k_perp,0,0,0)=p(7)
    eq(:,:,var_k_par,0,0,0)=p(8)
    do k=1,n
      do i=1,7
        call jet(i,q(i,:,k))
        call jet(i+7,prev(i,:,k))
      end do
      call jet(var_rho_equil,ref(1,:,k))
      call jet(var_T_equil,ref(2,:,k))
      b=vac(:,k)
      g=q(1,2:4,k)
      b2=dot_product(b,b)
      call jet(var_chi,[0.d0,b,0.d0])
      call jet(var_Bv2,[b2,grad(:,k),0.d0])
      eq(:,:,var_B2,0,0,0)=b2*(1+dot_product(g,g))-dot_product(g,b)**2
      do i=1,7
        tmp=evaluate(rhs_semianalytic(i))
        rhs(i,:,k)=tmp(1,:)
        do j=1,7
          mat(j,:,i,:,k)=evaluate(amat_semianalytic(i,j))
        end do
      end do
    end do
  end subroutine
end module
#endif
