! Run against an unmodified, shared-temperature JOREK Model 600 build.
! See docs/kinetic_neutrals.md. This is a standalone verification driver.
program capture_kinetic_neutrals
  use mpi
  use mod_jorek_timestepping, only: jorek_timestep_action, new_jorek_timestep_action
  use mod_coupling_settings, only: use_ncs
  use nodes_elements, only: node_list, element_list, aux_node_list
  use phys_module
  use particle_tracer, only: run => sim
  use mod_particle_types, only: particle_kinetic_leapfrog
  use mod_fields_linear, only: jorek_fields_interp_linear
  use mod_particle_evolution, only: evolve_particle_group
  use mod_pcg32_rng, only: pcg32_rng
  use mod_project_particles, only: projection, new_projection
  use mod_uncoupled_projection, only: project_only
  use mod_interp_splinear, only: AllocFspline, ConstructFspline
  use coupling_variables, only: rho_idx_kin, mom_par_idx_kin, E_idx_kin
  implicit none
  type(jorek_timestep_action) :: fluid
  type(projection) :: sources
  type(pcg32_rng), allocatable :: rng(:)
  integer :: i, j, ierr
  real*8 :: r0, z0, smoothing
  character(16) :: control

  call run%initialize(skip_jorek2help=.true.,num_groups=1)
  if (run%n_mpi /= 2) error stop "Run with two MPI processes"
  use_ncs = .true.
  ! Match the fixed wall used by the rectangular JOREX case.
  bcs(:)%mach1 = .false.
  bcs(:)%dirichlet%Vpar = .true.
  bcs(:)%dirichlet%rho = .true.
  bcs(:)%dirichlet%T = .true.
  use_mumps_prj = .true.
  use_pastix_prj = .false.
  use_strumpack_prj = .false.
  fix_axis_nodes = .false.
  use_manual_random_seed = .true.
  use_fixed_rng_value = .false.
  find_RZ_nearby_iter = 16
  i_plane_rtree = 1
  find_RZ_nearby_tol = 1.d-22
  rho_min_neg = -1.d12
  T_min_neg = -1.d12
  rho_1 = 0.01d0
  T_1 = 1.d-7
  corr_neg_temp_coef = 0.5d0
  corr_neg_dens_coef = 0.5d0
  F0 = 15.d0
  central_density = 1.25d0
  central_mass = 2.014d0
  tstep = 1.d0
  call run%set_t_norm()
  run%tstep_fluid_si = tstep * run%t_norm
  n_aux_var = 6
  rho_idx_kin = 1
  mom_par_idx_kin = 2
  E_idx_kin = 3

  allocate(jorek_fields_interp_linear::run%fields)
  run%fields%static = .true.
  run%fields%node_list => node_list
  run%fields%element_list => element_list
  associate(nodes=>run%fields%node_list, cells=>run%fields%element_list)
    call init_node_list(nodes,9,36,n_var)
    nodes%n_nodes = 0
    cells%n_elements = 0
    XR_r = 9999.d0
    XR_z = 9999.d0
    n_radial = 0
    n_flux = 0
    psi_axis_init = 0.d0
    rect_grid_vac_psi = 0.d0
    call grid_bezier_square(3,3,9.d0,11.d0,-1.d0,1.d0,.true.,nodes,cells)
    nodes%node%constrained = .false.
    cells%element(1:4)%n_sons = 0
    cells%element(1:4)%father = 0
    do i=1,9
      associate(node=>nodes%node(i))
        r0 = node%x(1,1,1)-10.d0
        z0 = node%x(1,1,2)
        node%values(1,:,1) = [-0.24d0*(1-r0**2)*(1-z0**2), &
             0.48d0*r0*(1-z0**2),0.48d0*z0*(1-r0**2),-0.96d0*r0*z0]
        node%values(2,:,1) = [0.25d0*z0,0.d0,0.25d0,0.d0]
        node%values(1,:,2) = [1.d-4*r0,1.d-4,0.d0,0.d0]
        node%values(3,:,2) = [2.d-4*z0,0.d0,2.d-4,0.d0]
        node%values(1,1,5) = 0.7d0+0.12d0*r0
        node%values(1,1,6) = 9.d-4+3.d-4*z0
        node%values(2,1,6) = 2.d-4
        node%values(1,1,7) = 0.003d0
        node%values(3,1,7) = -0.002d0
      end associate
    enddo
    call get_command_argument(1,control)
    smoothing = 1.d-10
    if (control == 'mass') smoothing = 0.d0
    sources = new_projection(nodes,cells,filter_hyper=smoothing,filter_hyper_n0=smoothing, &
                             do_dirichlet=.false.,calc_integrals=.false.)
    allocate(sources%rhs(4,4,4,3,n_aux_var),source=0.d0)
  end associate

  ! Only rank zero owns a particle. Both ranks participate in the solve.
  allocate(rng(1))
  call rng(1)%initialize(1,17,1,1)
  associate(g=>run%groups(1))
    g%coupling_scheme = 'ncs'
    g%use_kin_cx = control /= 'off'
    g%mass = 2.d0
    allocate(particle_kinetic_leapfrog::g%particles(1-run%my_id))
    if (run%my_id == 0) then
      select type (p=>g%particles(1))
      type is (particle_kinetic_leapfrog)
        p%x = [9.995d0,0.32d0,-0.74d0]
        p%st = [0.995d0,0.32d0]
        p%i_elm = 3
        p%weight = 2.d16
        p%v = [80000.d0,10000.d0,-55000.d0]
        p%q = 0
      end select
    endif
    ! Constant synthetic CCD spline in normalized SI units, no file I/O.
    associate(a=>g%ad%CCD)
      allocate(a%GRC(4,4,0:1),a%GRCFspline(0:1))
      a%GRC = log10(6.d-14)
      call AllocFspline(a%GRCFspline(1),4,4)
      a%GRCFspline(1)%xspline = [3.d0,4.d0,5.d0,6.d0]
      a%GRCFspline(1)%ylinear = [18.d0,19.d0,20.d0,21.d0]
      call ConstructFspline(a%GRCFspline(1),a%GRC(:,:,1))
    end associate
  end associate
  call evolve_particle_group(run,1,sources,rng,run%tstep_fluid_si/4.d0,4)
  call project_only(sources,run)
  if (run%my_id == 0) then
    select type (p=>run%groups(1)%particles(1))
    type is (particle_kinetic_leapfrog)
      write(*,'(A,I3,6ES25.16)') 'PARTICLE ',p%i_elm,p%x,p%v
    end select
    do i=1,9
      do j=1,4
        write(*,'(A,2I3,6ES25.16)') 'SOURCE ',i,j,sources%node_list%node(i)%values(:,j,2:3)
      enddo
    enddo
  endif
  aux_node_list => sources%node_list
  fluid = new_jorek_timestep_action(aux_node_list)
  call fluid%do(run)
  if (run%my_id==0) then
    do i=1,9
      do j=1,4
        write(*,'(A,2I3,6ES25.16)') 'FLUID ',i,j,node_list%node(i)%deltas(:,j,6:7)
      enddo
    enddo
  endif
  call MPI_Finalize(ierr)
end program
