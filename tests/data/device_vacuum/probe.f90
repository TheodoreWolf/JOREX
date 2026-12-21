! Link to the six unmodified routines selected by tools/capture_device_vacuum.py.
program probe
  use constants
  use vacuum, only: pf_coils
  use gauss
  use mod_basisfunctions, only: basisfunctions1
  use response
  implicit none
  type(t_coil), allocatable :: coils(:)
  real*8, allocatable :: xy(:,:), psi(:), B(:,:,:), current(:)
  real*8, allocatable :: drive(:,:), load(:,:,:), unit_field(:,:)
  real*8 :: H(2,2), dH(2,2), scale(2,2), ctrl(2,2,2), point(2), tangent(2), field(2), bt
  real*8 :: p(6), q(6), r0, z0, br, bz, flux
  integer :: i, j, k, a, bnd, ne, nn, nc, drives
  character(len=512) :: path

  call get_command_argument(1,path)
  call read_coils(coils,trim(path))
  nc = size(coils)
  allocate(pf_coils(nc), current(nc))
  pf_coils%current = 0.d0
  call get_command_argument(2,path)
  open(10,file=trim(path),status='old',action='read')
  read(10,*) ne, nn
  allocate(xy(2,nn), psi(nn), B(2,nn,nc))
  do i=1,ne
    read(10,*) j, a, bnd, p, q
    xy(:,a) = p(1:2)
    xy(:,bnd) = q(1:2)
  enddo
  close(10)

  do k=1,nc
    call psi_coils(coils(k:k),xy(1,:),xy(2,:),psi,[1.d0])
    do i=1,nn
      call B_coil_unit(coils(k),xy(1,i),xy(2,i),B(:,i,k))
      write(*,'(3es26.17)') psi(i), B(:,i,k)
    enddo
  enddo

  read(*,*) drives, r0, z0
  allocate(drive(nc,drives))
  do j=1,drives
    read(*,*) current
    drive(:,j) = current
    call psi_coils(coils,xy(1,:),xy(2,:),psi,current)
    do i=1,nn
      write(*,'(3es26.17)') psi(i), matmul(B(:,i,:),current)
    enddo
  enddo

  if (drives == 1) stop
  ! Independent interior ring for the exterior boundary-value test, 1 MA-turn.
  do i=1,nn
    call Greens_functions(xy(1,i),xy(2,i),r0,z0,br,bz,flux)
    write(*,'(3es26.17)') mu_zero*1.d6*[flux, -br, -bz]
  enddo
  ! Assemble the signed weak boundary load directly on the ITER cubic edges.
  allocate(load(2,nn,drives+1),unit_field(2,nc))
  load = 0.d0
  open(10,file=trim(path),status='old',action='read')
  read(10,*) ne, nn
  do i=1,ne
    read(10,*) j, a, bnd, p, q
    scale(1,:) = p(5:6)
    scale(2,:) = q(5:6)
    ctrl(:,1,1) = p(1:2)
    ctrl(:,1,2) = p(3:4)
    ctrl(:,2,1) = q(1:2)
    ctrl(:,2,2) = q(3:4)
    do j=1,n_gauss
      call basisfunctions1(xgauss(j), H, dH)
      H = H*scale
      dH = dH*scale
      do k=1,2
        point(k) = sum(ctrl(k,:,:)*H)
        tangent(k) = sum(ctrl(k,:,:)*dH)
      enddo
      do k=1,nc
        call B_coil_unit(coils(k),point(1),point(2),unit_field(:,k))
      enddo
      call Greens_functions(point(1),point(2),r0,z0,br,bz,flux)
      do k=1,drives+1
        if (k <= drives) then
          field = matmul(unit_field,drive(:,k))
        else
          field = -mu_zero*1.d6*[br,bz]
        endif
        bt = -dot_product(tangent,field)*wgauss(j)
        load(:,a,k) = load(:,a,k) + H(1,:)*bt
        load(:,bnd,k) = load(:,bnd,k) + H(2,:)*bt
      enddo
    enddo
  enddo
  close(10)
  write(*,'(es26.17)') load
end program probe
