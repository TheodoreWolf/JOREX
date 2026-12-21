! Exercise the upstream OPEN-ADAS reader and the bound GRC_spl method.
program ccd_probe
  use constants, only: EL_CHG, K_BOLTZ
  use mod_openadas, only: ADF11_all, read_adf11
  implicit none
  type(ADF11_all) :: ad
  real*8 :: n, t, rate, dt, dn
  real*8, parameter :: kelvin_per_ev = EL_CHG / K_BOLTZ
  integer :: ios, out
  ad = read_adf11(1, '96_h', './')
  open(newunit=out, file='rates.txt', status='replace')
  do
    read(*, *, iostat=ios) n, t
    if (ios < 0) exit
    if (ios > 0) error stop 'invalid probe input'
    call ad%ccd%interp(1, log10(n), log10(t*kelvin_per_ev), rate, dt, dn)
    write(out, '(3ES26.16E3)') rate, dn, dt*kelvin_per_ev
  end do
  close(out)
end program

! spline.f90 only needs unit-stride DCOPY. Keep this probe BLAS-independent.
subroutine dcopy(n, x, incx, y, incy)
  implicit none
  integer, intent(in) :: n, incx, incy
  real*8, intent(in) :: x(n)
  real*8, intent(out) :: y(n)
  if (incx /= 1 .or. incy /= 1) error stop 'expected unit stride'
  y = x
end subroutine
