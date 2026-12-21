! Minimal environment for the unmodified model199/mod_elt_matrix.f90.
! Fixed transport, zero sources and axisymmetric geometry. No MPI or solver.
module data_structure
  use mod_parameters
  use gauss
  implicit none
  type type_element
    real(8) :: size(4,n_degrees)
    integer :: vertex(4)
  end type
  type type_node
    real(8) :: x(1,n_degrees,2), values(n_tor,n_degrees,n_var), deltas(n_tor,n_degrees,n_var)
    integer :: index(n_degrees), boundary, parent_elem, parents(2)
    logical :: constrained=.false., axis_node=.false.
    real(8) :: ref_lambda, ref_mu
  end type
  ! Lists for the optional fixed-wall and update_values comparison.
  type type_element_list
    integer :: n_elements
    type(type_element), allocatable :: element(:)
  end type
  type type_node_list
    integer :: n_nodes
    type(type_node), allocatable :: node(:)
  end type
  type type_bnd_node_list
  end type
  type type_SP_MATRIX
    integer :: i_tor_min=1, i_tor_max=n_tor
    real(8), allocatable :: dense(:,:)
  end type
  type type_RHS
    real(8), allocatable :: val(:)
  end type
  type workspace
    real(8), dimension(n_plane,n_var,n_gauss,n_gauss) :: &
        eq_g, eq_s, eq_t, eq_st, eq_ss, eq_tt, eq_p, delta_g, delta_s, delta_t
  end type
  type(workspace), target :: thread_struct(1)
end module

module phys_module
  use mod_parameters
  implicit none
  integer :: mode(n_tor) = [0,1,1], mode_coord(1) = 0
  real(8) :: tstep, tstep_prev, time_evol_theta, time_evol_zeta, F0
  real(8) :: eta, eta_num, visco, eta_ohmic, D_par, D_perp, ZK_par, ZK_perp
  real(8), parameter :: gamma=5d0/3d0
  real(8) :: visco_num=0d0
  logical, parameter :: keep_n0_const=.false., treat_axis=.false.
  logical, parameter :: keep_current_prof=.false., eta_T_dependent=.false., visco_T_dependent=.false.
  ! Temperature dependence stays off. The optional X-point test straddles
  ! both thresholds on the synthetic element.
  real(8), parameter :: T_0=1d0, T_max_eta=1d0, T_max_eta_ohm=1d0
  real(8), parameter :: D_prof_neg_thresh=1.1d0, ZK_prof_neg_thresh=0.8d0, D_prof_neg=0.17d0, ZK_prof_neg=0.13d0
end module

module tr_module
end module

module diffusivities
  use phys_module, only: D_perp, ZK_perp
contains
  real(8) function get_dperp(p)
    real(8) :: p
    get_dperp = D_perp
  end function
  real(8) function get_zkperp(p)
    real(8) :: p
    get_zkperp = ZK_perp
  end function
end module

module corr_neg
contains
  real(8) function corr_neg_temp(t)
    real(8) :: t
    corr_neg_temp = t
  end function
end module

module equil_info
contains
  real(8) function get_psi_n(psi,z)
    real(8) :: psi,z
    get_psi_n = psi
  end function
end module

module mod_sources
contains
  subroutine sources(xpoint,config,z,zx,psi,axis,boundary,particles,heat)
    logical :: xpoint
    integer :: config
    real(8) :: z,zx(2),psi,axis,boundary,particles,heat
    particles = 0d0
    heat = 0d0
  end subroutine
end module
