! Called once from the disposable Model 600 main after initialise_basis.
! The shared stream contains only the grid and the unevolved initial data.
subroutine diverted_driver()
  use data_structure, only: type_node, type_node_list, type_element_list, &
       init_node_list, new_thread_buffers, thread_struct
  use mod_parameters, only: n_tor, n_plane, n_order, n_var, with_TiTe
  use phys_module, only: xpoint, xcase, tstep, tstep_prev, nstep, index_now, &
       index_start, bc_natural_open, Z_xpoint_limit, axis_srch_radius
  use equil_info, only: ES, find_xpoint
  use mod_elt_matrix, only: element_matrix
  use mod_boundary_matrix_open, only: boundary_matrix_open
  implicit none
  type(type_node_list) :: grid
  type(type_element_list), allocatable :: mesh
  type(type_node) :: nodes(4)
  integer, parameter :: m = 16*n_var
  real(8) :: edge(m,m), load(m)
  real(8), allocatable :: a(:,:), b(:), scale(:)
  integer, allocatable :: pivot(:), plate(:)
  logical, allocatable :: fixed(:)
  integer :: ids(m), vertex(2), direction(2), i, j, k, f, p, e, v, d, n, nn, nd, ne, step, info

  if (n_tor/=1 .or. n_plane/=1 .or. n_order/=3 .or. n_var/=7 .or. with_TiTe) error stop 'wrong build'
  if (.not.xpoint .or. xcase/=3) error stop 'expected a double null'
  call new_thread_buffers()
  open(81,file='mesh.bin',form='unformatted',access='stream',status='old')
  read(81) nn, nd, ne
  n = nd*n_var
  allocate(mesh, plate(ne), fixed(n), pivot(n), a(n,n), b(n), scale(n))
  call init_node_list(grid, nn, nd, n_var)
  fixed = .false.
  do i=1,nn
    associate (node => grid%node(i))
      read(81) node%index, node%boundary, node%x, node%values
      ! Bit 1 is the target, bit 2 a wall/dome. Their common value
      ! belongs to the wall, but the target tangent is free there.
      do d=1,3
        if (.not.btest(node%boundary,0) .and. d==2) cycle
        if (.not.btest(node%boundary,1) .and. d==3) cycle
        if (node%boundary==0) cycle
        k = n_var*(node%index(d)-1)
        fixed(k+1:k+n_var) = .true.
        if (bc_natural_open .and. (d==2 .or. node%boundary==1)) fixed(k+5:k+n_var) = .false.
      enddo
    end associate
  enddo
  mesh%n_elements = ne
  do e=1,ne
    read(81) mesh%element(e)%vertex, mesh%element(e)%size, plate(e)
  enddo
  close(81)

  tstep_prev = tstep
  index_start = 0
  ES%LCFS_is_lost = .false.
  ES%xpoint = xpoint
  ES%xcase = xcase
  Z_xpoint_limit = [-0.4d0,0.4d0]
  axis_srch_radius = 0.5d0
  open(82,file='steps.bin',form='unformatted',access='stream',status='replace')
  do step=1,nstep
    index_now = step
    call find_axis(0,grid,mesh,ES%psi_axis,ES%R_axis,ES%Z_axis,ES%i_elm_axis,ES%s_axis,ES%t_axis,info)
    if (info/=0) error stop 'axis search failed'
    ES%initialized = .true.
    call find_xpoint(0,grid,mesh,ES%psi_xpoint,ES%R_xpoint,ES%Z_xpoint, &
                     ES%i_elm_xpoint,ES%s_xpoint,ES%t_xpoint,xcase,info)
    if (info/=0) error stop 'X-point search failed'
    ES%psi_bnd = minval(ES%psi_xpoint)
    write(82) ES%psi_axis, ES%psi_xpoint, ES%Z_xpoint
    a = 0
    b = 0
    do e=1,ne
      associate (el => mesh%element(e), w => thread_struct(1))
        nodes = grid%node(el%vertex)
        k = 0
        do v=1,4
          do d=1,4
            do f=1,n_var
              k = k+1
              ids(k) = (nodes(v)%index(d)-1)*n_var+f
            enddo
          enddo
        enddo
        call element_matrix(el,nodes,xpoint,xcase,ES%R_axis,ES%Z_axis,ES%psi_axis,ES%psi_bnd, &
                            ES%R_xpoint,ES%Z_xpoint,w%ELM,w%RHS,1,1,1)
        p = plate(e)
        if (bc_natural_open .and. p/=0) then
          if (p/=1 .and. p/=3) error stop 'expected constant-t targets'
          nodes = grid%node(cshift(el%vertex,p-1))
          vertex = [p,p+1]
          direction = [1,2]
          edge = 0
          load = 0
          call boundary_matrix_open(vertex,direction,el,nodes,xpoint,xcase,ES%R_axis,ES%Z_axis, &
                                    ES%psi_axis,ES%psi_bnd,ES%R_xpoint,ES%Z_xpoint,edge,load,1,1)
          ! Exclude fixed corner test functions from the natural integral.
          do i=1,m
            if (fixed(ids(i))) cycle
            w%RHS(i) = w%RHS(i) + load(i)
            w%ELM(i,:) = w%ELM(i,:) + edge(i,:)
          enddo
        endif
        do i=1,m
          b(ids(i)) = b(ids(i)) + w%RHS(i)
          do j=1,m
            a(ids(i),ids(j)) = a(ids(i),ids(j)) + w%ELM(i,j)
          enddo
        enddo
      end associate
    enddo
    do i=1,n
      if (fixed(i)) a(i,i) = 1.d12
    enddo
    scale = maxval(abs(a),dim=2)
    do j=1,n
      a(:,j) = a(:,j)/scale
    enddo
    b = b/scale
    call dgesv(n,1,a,n,pivot,b,n,info)
    if (info/=0) error stop 'DGESV failed'
    write(82) b
    do i=1,nn
      associate (node => grid%node(i))
        do d=1,4
          k = n_var*(node%index(d)-1)
          node%deltas(1,d,:) = b(k+1:k+n_var)
        enddo
        node%values = node%values + node%deltas
      end associate
    enddo
  enddo
  close(82)
end subroutine diverted_driver
