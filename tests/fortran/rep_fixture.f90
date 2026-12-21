! Link-time adapter for the prescribed-moment regression in docs/runaways.md.
! Run one OpenMP thread per rank. Only the auxiliary inputs and their
! indexing switch change during this call to the upstream element kernel.
subroutine rep_fixture(el, nodes, xp, xc, ra, za, pa, pb, rx, zx, elm, rhs, tid, &
                       p, n, k, kn, rp, rk, g, s, t, dp, ss, st, tt, dg, ds, dt, &
                       imin, imax, aux, pnn, terms)
  use mod_elt_matrix_fft, only: element_matrix_fft
  use data_structure, only: type_node, type_element, n_vertex_max, n_tor, n_degrees
  use mod_coupling_settings, only: use_rep
  use phys_module, only: n_aux_var
  use coupling_variables, only: p_par_idx_kin, p_perp_idx_kin, j_phi_idx_kin
  implicit none
  type(type_element) :: el
  type(type_node) :: nodes(n_vertex_max), prescribed(n_vertex_max)
  type(type_node), optional :: aux(n_vertex_max)
  integer :: tid, xc, imin, imax, i, before
  logical :: xp
  logical, optional :: terms
  real*8 :: ra, za, pa, pb, rx(2), zx(2), elm(*), rhs(*)
  real*8 :: p(*), n(*), k(*), kn(*), rp(*), rk(*), g(*), s(*), t(*), dp(*)
  real*8 :: ss(*), st(*), tt(*), dg(*), ds(*), dt(*), pnn(*)
  if (n_tor /= 5 .or. n_degrees /= 4) error stop 'Expected five slots and cubic elements'
  before = n_aux_var
  n_aux_var = 3
  p_par_idx_kin = 1
  p_perp_idx_kin = 2
  j_phi_idx_kin = 3
  use_rep = .true.
  do i = 1, n_vertex_max
    allocate(prescribed(i)%values(n_tor,n_degrees,3))
    prescribed(i)%values = 0.d0
    prescribed(i)%values(1,1,1) = 3.d-7
    prescribed(i)%values(1,1,2) = 1.d-7
    prescribed(i)%values(2,:,1) = 2.d-7 * nodes(i)%x(1,:,2)
    prescribed(i)%values(2,:,2) = -6.d-8 * nodes(i)%x(1,:,2)
    prescribed(i)%values(1,1,3) = 0.25d0
    prescribed(i)%values(3,1,3) = 0.10d0
  end do
  call element_matrix_fft(el, nodes, xp, xc, ra, za, pa, pb, rx, zx, elm, rhs, tid, &
                          p, n, k, kn, rp, rk, g, s, t, dp, ss, st, tt, dg, ds, dt, &
                          imin, imax, prescribed, pnn, terms)
  use_rep = .false.
  n_aux_var = before
end subroutine
