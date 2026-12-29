! Standalone Model 600 orbit reference. Build and run as in docs/guiding_centers.md.
program capture_guiding_centers
  use mpi
  use nodes_elements, only: node_list, element_list, aux_node_list
  use phys_module
  use particle_tracer, only: run => sim
  use mod_particle_types, only: particle_gc_relativistic, particle_kinetic_relativistic
  use mod_jorek_timestepping, only: jorek_timestep_action, new_jorek_timestep_action
  use mod_coupling_settings, only: use_rep
  use mod_particle_evolution, only: evolve_particle_group
  use mod_pcg32_rng, only: pcg32_rng
  use mod_project_particles, only: projection, new_projection
  use mod_uncoupled_projection, only: project_only
  use coupling_variables, only: P_par_idx_kin, P_perp_idx_kin, j_Phi_idx_kin
  use mod_coordinate_transforms, only: vector_cylindrical_to_cartesian
  use mod_pusher_tools, only: get_orthonormals
  use mod_fields_linear, only: jorek_fields_interp_linear
  use mod_gc_relativistic, only: runge_kutta_fixed_dt_gc_push_jorek, &
       runge_kutta_fixed_dt_gc_push_jorek_radreact, relativistic_gc_momenta_from_E_cospitch
  use mod_ccoll_relativistic, only: ccoll_data, ccoll_gc_relativistic_explicitpush
  use constants, only: MASS_ELECTRON, ATOMIC_MASS_UNIT, EL_CHG, SPEED_OF_LIGHT
  implicit none
  type(particle_gc_relativistic) :: gc, initial
  type(jorek_timestep_action) :: fluid
  type(projection) :: sources
  type(pcg32_rng), allocatable :: rng(:)
  type(ccoll_data) :: table
  real*8 :: r0, z0, mi, me, dt, t, uout, xiout
  real*8 :: electric(3), bvec(3), bhat(3), e1(3), e2(3), pperp, flux, pot
  integer :: i, j, ierr, control, k
  character(8) :: run_mode

  call run%initialize(skip_jorek2help=.true.,num_groups=1)
  call get_command_argument(1, run_mode)
  if (run%my_id == 0) open(321,file="gc.dat",status="replace")
  use_rep = .true.
  bcs(:)%mach1 = .false.
  bcs(:)%dirichlet%Vpar = .true.
  bcs(:)%dirichlet%rho = .true.
  bcs(:)%dirichlet%T = .true.
  use_mumps_prj = .true.
  use_pastix_prj = .false.
  use_strumpack_prj = .false.
  fix_axis_nodes = .false.
  n_aux_var = 3
  P_par_idx_kin = 1
  P_perp_idx_kin = 2
  j_Phi_idx_kin = 3
  find_RZ_nearby_iter = 16
  i_plane_rtree = 1
  find_RZ_nearby_tol = 1.d-22
  F0 = 15.d0
  central_density = 1.25d0
  central_mass = 2.014d0
  call run%set_t_norm()
  dt = 4.d-9
  tstep = dt / run%t_norm
  tstep_n(1) = tstep
  if (nstep_n(1) < 4 .or. run%n_mpi /= 2) error stop "Use nstep_n=4 and two MPI ranks"
  run%tstep_fluid_si = dt
  me = MASS_ELECTRON / ATOMIC_MASS_UNIT
  mi = central_mass * ATOMIC_MASS_UNIT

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
        node%values = 0.d0
        node%deltas = 0.d0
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
        node%deltas(2,:,1) = [1.d-6*r0*z0,1.d-6*z0,1.d-6*r0,1.d-6]
      end associate
    enddo
  end associate
  initial%x = [9.995d0,0.32d0,-0.74d0]
  initial%st = [0.995d0,0.32d0]
  initial%i_elm = 3
  initial%q = -1
  initial = relativistic_gc_momenta_from_E_cospitch(initial, &
       2.1d6 + MASS_ELECTRON*SPEED_OF_LIGHT**2/EL_CHG,0.76d0,me,run%fields,0.d0)
  do control=0,1
    gc = initial
    do j=0,16
      if (gc%i_elm <= 0) error stop "lost marker"
      if (run%my_id == 0) write(321,'(A,2I4,5ES26.17)') 'ORBIT ',control,j,gc%x,gc%p
      t = j*dt
      if (control == 0) then
        call runge_kutta_fixed_dt_gc_push_jorek(run%fields,t,dt,me,gc)
      else
        call runge_kutta_fixed_dt_gc_push_jorek_radreact(run%fields,t,dt,me,gc)
      end if
    end do
  end do
  ! For u above the last tabulated point the JOREK routines use scaled Bessels.
  table%u = [0.01d0, 0.1d0]
  table%theta = [1.d-8,1.d-1]
  table%mi = [mi]
  table%Z0 = [1]
  call ccoll_gc_relativistic_explicitpush(table,MASS_ELECTRON,-1_1,1.25d20, &
       1000.d0*EL_CHG/(MASS_ELECTRON*SPEED_OF_LIGHT**2), [1.25d20], &
       [500.d0*EL_CHG/(mi*SPEED_OF_LIGHT**2)], 4.d0,uout,0.76d0,xiout, &
       1.d-4,[1.d0,-1.d0],1.d-4,ierr)
  if (ierr /= 0) error stop "bad pitch"
  if (run%my_id == 0) write(321,'(A,2ES26.17)') 'COLLISION ',uout,xiout

  ! evolve_REs deposits full orbits only. At each guiding-center location,
  ! two colocated markers with opposite perpendicular momentum integrate
  ! the gyrophase dependence of all three REP moments exactly.
  if (run_mode == 'on' .or. run_mode == 'off') then
    sources = new_projection(node_list,element_list,filter_hyper=1.d-10,filter_hyper_n0=1.d-10, &
                             do_dirichlet=.false.,calc_integrals=.false.)
    allocate(sources%rhs(4,4,4,3,n_aux_var),source=0.d0)
    allocate(rng(1))
    call rng(1)%initialize(1,17,1,1)
    aux_node_list => sources%node_list
    fluid = new_jorek_timestep_action(aux_node_list)
    gc = initial
    associate(g=>run%groups(1))
      g%coupling_scheme = 'rep'
      g%mass = me
      allocate(particle_kinetic_relativistic::g%particles(merge(2,0,run%my_id==0)))
      do k=1,3
        t = (k-1)*dt
        call run%fields%calc_EBpsiU(t,gc%i_elm,gc%st,gc%x(3),electric,bvec,flux,pot)
        bhat = bvec/norm2(bvec)
        call get_orthonormals(bhat,e1,e2)
        pperp = sqrt(2*me*norm2(bvec)*gc%p(2))
        do i=1,size(g%particles)
          select type (p=>g%particles(i))
          type is (particle_kinetic_relativistic)
            p%x = gc%x
            p%st = gc%st
            p%i_elm = gc%i_elm
            p%weight = 1.d16
            p%q = -1
            p%p = vector_cylindrical_to_cartesian(gc%x(3),gc%p(1)*bhat+(-1)**i*pperp*e1)
          end select
        end do
        sources%rhs = 0.d0
        call evolve_particle_group(run,1,sources,rng,1.d-12,1)
        if (run_mode == 'off') sources%rhs = 0.d0
        call project_only(sources,run)
        call runge_kutta_fixed_dt_gc_push_jorek_radreact(run%fields,t,dt,me,gc)
        call fluid%do(run)
        if (run%my_id == 0) then
          write(321,'(A,I4,5ES26.17)') 'COUPLED ',k,gc%x,gc%p
          do i=1,9
            do j=1,4
              write(321,'(A,3I4,9ES26.17)') 'MOMENT ',k,i,j,sources%node_list%node(i)%values(:,j,1:3)
              write(321,'(A,3I4,6ES26.17)') 'FLUID ',k,i,j,node_list%node(i)%deltas(:,j,1:2)
            enddo
          enddo
        end if
      end do
    end associate
  end if
  if (run%my_id == 0) close(321)
  call MPI_Finalize(ierr)
end program
