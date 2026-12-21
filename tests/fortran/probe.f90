program probe
  use mod_elt_matrix
  use mod_basisfunctions
  use basis_at_gaussian
  use data_structure
  use phys_module
  implicit none
  integer, parameter :: n = n_tor * n_var * n_degrees * n_vertex_max
  real(8), allocatable :: matrix(:,:), rhs(:)
  real(8) :: q(7), b(4,4,6)
  type(type_element) :: element
  type(type_node) :: nodes(4)
  integer :: i,j
  character(16) :: option

  if (n_order /= 3 .or. n_tor /= 3 .or. n_plane /= 4 .or. n_period /= 1 .or. &
      n_coord_tor /= 1 .or. n_gauss /= 4) error stop "Expected default cubic model 199 settings"
  call initialise_basis()
  open(10,file='reference.bin',access='stream',form='unformatted',status='replace')
  write(10) Xgauss, Wgauss, HZ, HZ_p, HZ_pp
  q = [0d0,Xgauss,0.5d0,1d0]
  do i=1,7
    do j=1,7
      call basisfunctions(q(i),q(j),b(:,:,1),b(:,:,2),b(:,:,3),b(:,:,4),b(:,:,5),b(:,:,6))
      write(10) b
    end do
  end do

  open(11,file='element.bin',access='stream',form='unformatted',status='old')
  read(11) tstep,tstep_prev,time_evol_theta,time_evol_zeta,F0,eta,eta_num,visco, &
           eta_ohmic,D_par,D_perp,ZK_par,ZK_perp
  read(11) element%size
  do i=1,4
    read(11) nodes(i)%x,nodes(i)%values,nodes(i)%deltas
  end do
  close(11)
  allocate(matrix(n,n),rhs(n))
  call get_command_argument(1,option)
  call element_matrix(element,nodes,option=='xpoint',0,0d0,0d0,0d0,0d0,[0d0,0d0],[0d0,0d0], &
                      matrix,rhs,1,1,n_tor)
  associate (w => thread_struct(1))
    write(10) w%eq_g,w%eq_s,w%eq_t,w%eq_p,w%eq_st,w%eq_ss,w%eq_tt
  end associate
  write(10) rhs,matrix
  close(10)
end program
