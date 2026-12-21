! Copy to the pinned JOREK source root and run make target_probe.
! Use the stock cubic, three-harmonic/four-plane build with Model 303,
! Model 401 or either Model 600 thermal layout with fluid neutrals.
program target_probe
  use data_structure
  use phys_module
  use mod_boundary_conditions
  use mod_boundary_matrix_open
  use basis_at_gaussian, only: initialise_basis
  implicit none
  integer, parameter :: width = n_var*n_tor, nd = 16*width
  integer, parameter :: trace(4) = [0,1,4,5]
  type(type_node_list) :: nl
  type(type_bnd_node_list) :: bl
  type(type_element_list) :: el
  type(type_SP_MATRIX) :: a
  real*8 :: rhs(nd), mat(nd,nd), zero(2), s
  integer :: i, j, k, row, scenario, vertices(2), directions(2)

  if (n_order /= 3 .or. n_tor /= 3 .or. n_plane /= 4) error stop
  call preset_parameters()
  mode = [0,1,1]
  call initialise_basis()
  f0 = 4.d0
  tstep = 0.02d0
  tstep_prev = tstep
  time_evol_theta = 0.6d0
  time_evol_zeta = 0.d0
  mach_one_bnd_integral = .false.
  zero = 0.d0
  allocate(nl%node(4))
  nl%n_nodes = 4
  el%n_elements = 1
  el%element(1)%vertex = [1,2,3,4]
  el%element(1)%size(:,1) = 1.d0
  el%element(1)%size(:,2) = [1,-1,-1,1]/3.d0
  el%element(1)%size(:,3) = [1,1,-1,-1]/3.d0
  el%element(1)%size(:,4) = [1,-1,1,-1]/9.d0
  ! Rotate the element numbering to put the same plate on side 3.
  if (command_argument_count() > 0) then
    el%element(1)%vertex = [3,4,1,2]
    el%element(1)%size(:,2:3) = -el%element(1)%size(:,2:3)
  endif
  do i=1,4
    associate (node => nl%node(i))
      allocate(node%values(n_tor,4,n_var),node%deltas(n_tor,4,n_var))
      node%index = 4*(i-1) + [1,2,3,4]
      node%boundary = merge(1,0,i <= 2)
      node%x = 0.d0
      node%values = 0.d0
      node%deltas = 0.d0
      s = i-1
      if (i > 2) then
        node%x(1,1,:) = [3.55d0-0.5d0*(i-3),-0.2d0]
        cycle
      endif
      node%x(1,1,:) = [3.d0+0.5d0*s,-1.d0]
      node%x(1,2,:) = [0.5d0,0.02d0-0.04d0*s]
      node%x(1,3,:) = [0.05d0,0.8d0]
      node%values(1,:,1) = [0.1d0+0.06d0*s,0.2d0-0.34d0*s,0.08d0,0.d0]
      node%values(1,2,2) = 0.013d0-0.021d0*s
      node%values(1,1:2,5) = [1.2d0+0.1d0*s,0.1d0]
      node%values(1,1:2,6) = [0.11d0+0.01d0*s,0.01d0]
      node%values(1,1:2,7) = [0.21d0+0.06d0*s,0.06d0]
      if (with_TiTe) node%values(1,1:2,8) = [0.2d0+0.04d0*s,0.04d0]
      node%values(2,1,5) = 0.02d0
      node%values(3,1,7) = -0.01d0
      node%values(2,2,1) = 0.003d0
    end associate
  enddo

  a%i_tor_min = 1
  a%i_tor_max = n_tor
  allocate(a%irn(nd**2),a%jcn(nd**2),a%val(nd**2))
  allocate(a%ija_size(16),a%ija_index(16,16),a%irn_jcn(16,16))
  a%ija_size = 16
  do i=1,16
    do j=1,16
      a%irn_jcn(i,j) = j
      a%ija_index(i,j) = ((i-1)*16+j-1)*width**2+1
    enddo
  enddo
  do scenario=1,3
    vpar_smoothing = scenario /= 1
    vpar_smoothing_coef = [0.09d0,0.07d0,0.004d0]
    if (scenario == 2) vpar_smoothing_coef = [0.1d0,0.d0,0.d0]
    rhs = 1.d0
    a%val = 0.d0
    a%irn = 0
    a%jcn = 0
    call boundary_conditions(0,nl,el,bl,[1],1,1,16,rhs,.true.,1,0.d0,0.d0,0.d0,0.d0,zero,zero,zero,a)
    mat = 0.d0
    do i=1,nd**2
      if (a%irn(i)>0) mat(a%irn(i),a%jcn(i)) = a%val(i)
    enddo
    call print_rows(7)
  enddo
#if JOREK_MODEL == 600
  if (.not.with_neutrals) error stop
  if (command_argument_count() > 0) stop
  vpar_smoothing = .false.
  vertices = [1,2]
  directions = [1,2]
  do scenario=1,4
    neutral_reflection = merge(0.d0,0.73d0,scenario == 1)
    min_sheath_angle = merge(0.d0,1.d0,scenario == 2)
    if (scenario == 4) then
      neutral_line_source(1) = 0.018d0
      neutral_line_R_start(1) = 3.25d0
      neutral_line_R_end(1) = 3.6d0
      neutral_line_Z_start(1) = -0.9d0
      neutral_line_Z_end(1) = -1.1d0
    endif
    rhs = 0.d0
    mat = 0.d0
    call boundary_matrix_open(vertices,directions,el%element(1),nl%node,.true.,1, &
                              0.d0,0.d0,0.d0,0.d0,zero,zero,mat,rhs,1,n_tor)
    call print_rows(var_rhon)
  enddo
#endif
contains
  subroutine print_rows(field)
    integer, intent(in) :: field
    do i=1,4
      do k=1,n_tor
        row = trace(i)*width+(field-1)*n_tor+k
        write(*,'(*(ES26.17))') rhs(row),(mat(row,trace(j)*width+1:(trace(j)+1)*width),j=1,4)
      enddo
    enddo
  end subroutine
end program
