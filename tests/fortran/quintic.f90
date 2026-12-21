! Compile the upstream basis with its quintic settings in a temporary directory.
module mod_parameters
  implicit none
  integer, parameter :: n_order = 5, n_degrees = 9
end module

include 'mod_basisfunctions.f90'

program probe
  use gauss
  use mod_basisfunctions
  implicit none
  real(8) :: h(4,9,6)
  integer :: i, j
  open(10, file='quintic.bin', form='unformatted', access='stream', status='replace')
  write(10) xgauss, wgauss
  do i = 1,n_gauss
    do j = 1,n_gauss
      call basisfunctions(xgauss(i), xgauss(j), h(:,:,1), h(:,:,2), h(:,:,3), h(:,:,4), h(:,:,5), h(:,:,6))
      write(10) h
    enddo
  enddo
  close(10)
end program
