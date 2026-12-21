! Apply a previous dense solution with JOREK, then build the next global
! system. The Python driver supplies the independent LAPACK solve.
program probe
  use data_structure
  use nodes_elements, only: nodes=>node_list, elements=>element_list
  use phys_module
  use basis_at_gaussian, only: initialise_basis
  use mod_elt_matrix
  use mod_boundary_conditions
  implicit none
  integer, parameter :: block=n_tor*n_var*n_degrees, local=4*block
  real(8) :: mag(n_tor),kin(n_tor)
  type(type_bnd_node_list) :: wall
  type(type_SP_MATRIX) :: matrix
  type(type_RHS) :: rhs
  real(8), allocatable :: a(:,:), b(:)
  integer :: ne,nn,total,e,i,j,k,v(4),rows(local),apply
  integer, allocatable :: cells(:)

  if (n_order/=5 .or. n_gauss/=8 .or. n_tor/=3 .or. n_plane/=4) error stop 'Wrong settings'
  call initialise_basis()
  open(10,file='input.bin',access='stream',form='unformatted',status='old')
  read(10) ne,nn,apply
  read(10) tstep,tstep_prev,time_evol_theta,time_evol_zeta,F0,eta,eta_num,visco, &
           eta_ohmic,D_par,D_perp,ZK_par,ZK_perp,visco_num
  total=block*nn
  allocate(nodes%node(nn),elements%element(ne),rhs%val(total))
  nodes%n_nodes=nn
  elements%n_elements=ne
  do i=1,nn
    associate (node=>nodes%node(i))
      read(10) node%boundary,node%x,node%values,node%deltas
      node%index=(i-1)*n_degrees+[(j,j=1,n_degrees)]
    end associate
  enddo
  do e=1,ne
    read(10) elements%element(e)%vertex,elements%element(e)%size
  enddo
  if (apply/=0) then
    read(10) rhs%val
    call update_values(elements,nodes,rhs)
  endif
  close(10)
  open(11,file='reference.bin',access='stream',form='unformatted',status='replace')
  do i=1,nn
    write(11) nodes%node(i)%values,nodes%node(i)%deltas
  enddo
  call energy(mag,kin)
  write(11) mag,kin
  if (tstep==0d0) stop

  allocate(matrix%dense(total,total),a(local,local),b(local),cells(ne))
  matrix%dense=0d0
  rhs%val=0d0
  do e=1,ne
    cells(e)=e
    v=elements%element(e)%vertex
    call element_matrix(elements%element(e),nodes%node(v),.false.,0,0d0,0d0,0d0,1d0, &
                        [0d0,0d0],[0d0,0d0],a,b,1,1,n_tor)
    do k=1,4
      rows((k-1)*block+1:k*block)=(v(k)-1)*block+[(j,j=1,block)]
    enddo
    rhs%val(rows)=rhs%val(rows)+b
    do j=1,local
      matrix%dense(rows,rows(j))=matrix%dense(rows,rows(j))+a(:,j)
    enddo
  enddo
  call boundary_conditions(0,nodes,elements,wall,cells,ne,1,nn*n_degrees,rhs%val, &
                           .false.,0,0d0,0d0,0d0,1d0,[0d0,0d0],[0d0,0d0],[0d0,0d0],matrix)
  write(11) rhs%val,matrix%dense
  close(11)
end program
