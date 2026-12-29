! Minimal storage for the pinned communication/mod_import_gvec.f90 on helical.dat.
module tr_module
  integer, parameter :: CAT_GRID=1
contains
  subroutine tr_allocate(a,i,j,k,l,m,n,name,cat)
    real(8), allocatable :: a(:,:,:)
    integer :: i,j,k,l,m,n,cat
    character(*) :: name
    allocate(a(i:j,k:l,m:n))
  end subroutine
  subroutine tr_deallocate(a,name,cat)
    real(8), allocatable :: a(:,:,:)
    integer :: cat
    character(*) :: name
    if (allocated(a)) deallocate(a)
  end subroutine
end module

module data_structure
  implicit none
  integer, parameter :: n_coord_tor=5,n_coord_period=5,n_period=5,n_order=3
  integer, parameter :: n_tht=8,n_flux=3,n_nodes_max=24,n_elements_max=16
  type node
    real(8) :: x(5,4,2),pressure(4),r_tor_eq(4),b_field(5,4,3),j_field(5,4,3),values(1)
    integer :: index(4),boundary,axis_dof
    logical :: axis_node,constrained
  end type
  type element
    integer :: vertex(4),neighbours(4)
    real(8) :: size(4,4)
  end type
  type type_node_list
    integer :: n_nodes=0
    type(node) :: node(n_nodes_max)
  end type
  type type_element_list
    integer :: n_elements=0
    type(element) :: element(n_elements_max)
  end type
end module

module phys_module
  implicit none
  real(8), parameter :: pi=acos(-1.d0), bloating_factor=1.d0
  logical, parameter :: treat_axis=.false.,fix_axis_nodes=.false.,force_central_node=.true.
end module

#include "mod_import_gvec.f90"
program capture_gvec
  use data_structure
  use mod_import_gvec
  implicit none
  type(type_node_list) :: nodes
  type(type_element_list) :: elements
  character(4096) :: path
  integer :: i,ierr
  call get_command_argument(1,path)
  call import_gvec(nodes,elements,trim(path),ierr)
  open(10,file="gvec.bin",form="unformatted",access="stream")
  do i=1,nodes%n_nodes
    associate(n=>nodes%node(i))
      write(10) n%x,n%pressure,n%r_tor_eq,n%b_field,n%j_field,n%index,n%boundary
    end associate
  end do
  do i=1,elements%n_elements
    write(10) elements%element(i)%vertex,elements%element(i)%size
  end do
  close(10)
end program
