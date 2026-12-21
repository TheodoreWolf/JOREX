! A single rank, a fixed wall and dense storage for the live Model 199 probe.
module mpi_mod
end module

module mod_integer_types
  integer, parameter :: int_all=8
end module

module vacuum
contains
  logical function is_freebound(harmonic,field)
    integer :: harmonic,field
    is_freebound=.false.
  end function
end module

module mod_axis_treatment
contains
  subroutine new_to_old_dofs_on_the_axis(nodes,i,v,w)
    use data_structure
    type(type_node_list) :: nodes
    integer :: i
    real(8) :: v(4),w(4)
    error stop 'No axis on the test grid'
  end subroutine
end module

module mod_assembly
contains
  subroutine boundary_conditions_add_one_entry(a,k,m,b,l,n,value,lo,hi,matrix)
    use data_structure
    integer :: a,k,m,b,l,n,lo,hi
    real(8) :: value
    type(type_SP_MATRIX) :: matrix
    integer :: row,col
    row=((a-1)*n_var+k-1)*n_tor+m
    col=((b-1)*n_var+l-1)*n_tor+n
    matrix%dense(row,col)=value
  end subroutine
  subroutine boundary_conditions_add_RHS()
    error stop 'Unexpected wall load'
  end subroutine
end module

module nodes_elements
  use data_structure
  type(type_element_list) :: element_list
  type(type_node_list) :: node_list
contains
  subroutine make_deep_copy_node(src,dst)
    type(type_node) :: src,dst
    dst=src
  end subroutine
end module
