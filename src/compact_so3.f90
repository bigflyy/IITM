#ifndef BEM_SO3_STORAGE_KIND
#define BEM_SO3_STORAGE_KIND 8
#endif
module iitm_block_input
implicit none
contains
subroutine read_line(unit,line)
 integer,intent(in)::unit
 character(*),intent(out)::line
 integer::i
 character::ch
 line=' '
 do i=1,len(line)
    read(unit)ch
    if(ch==achar(10))return
    line(i:i)=ch
 enddo
 error stop 'invalid block header length'
end subroutine

subroutine read_blocks(block_folder,order,vmax,offset,phase,coeff)
 character(*),intent(in)::block_folder
 integer,intent(in)::order,vmax
 integer(8),intent(in)::offset(-order:,-vmax:,:)
 complex(8),intent(in)::phase(:)
 complex(8),intent(out)::coeff(:,:,:)
 integer::s,p,unit,ell,az,nm,expected,i,j,first,cols,mirror,sgn,t,m,vq,op,ip
 integer::saved_order,nr,ntheta,sector,parity,done
 integer(8)::pos,bytes,idx
 integer,allocatable::degree(:),azimuth(:),pol(:)
 real(8)::ka,aspect
 character(96)::ri,first_ri
 character(512)::line
 character(16)::magic,block_name,first_magic
 real(8)::physics(2)
 integer::grid(2)
 complex(8),allocatable::tile(:,:)
 complex(8)::z
 do s=0,3
  expected=0
  do ell=1,order
   do az=-ell,ell
    if(modulo(az,6)==s)expected=expected+1
   enddo
  enddo
  allocate(degree(expected),azimuth(expected),pol(expected),tile(expected,32))
  i=0
  do ell=1,order
   do az=-ell,ell
    if(modulo(az,6)/=s)cycle
    i=i+1
    degree(i)=ell
    azimuth(i)=az
   enddo
  enddo
  do p=0,1
   write(block_name,'("s",I1,"p",I1,".bin")')s,p
   open(newunit=unit,file=trim(block_folder)//'/'//trim(block_name),access='stream', &
        form='unformatted',status='old',action='read')
   call read_line(unit,line)
   read(line,*)magic,ka,ri,aspect,saved_order,nr,ntheta,sector,parity,nm
   if(magic/='IITMHEX1'.and.magic/='IITMHEX2'.and.magic/='IITMHEX3'.and.magic/='IITMHEX4'.and. &
      magic/='IITMFAC1'.and.magic/='IITMFAC2'.and.magic/='IITMPLN1') error stop 'wrong IITM block format'
   if(s==0.and.p==0)then
    first_magic=magic; physics=[ka,aspect]; first_ri=ri; grid=[nr,ntheta]
   endif
   if(magic/=first_magic.or.ri/=first_ri.or.any(physics/=[ka,aspect]).or.any(grid/=[nr,ntheta]))error stop 'incompatible blocks'
   call read_line(unit,line)
   read(line,*)done
   inquire(unit=unit,pos=pos,size=bytes)
   if(saved_order/=order.or.nm/=expected.or.sector/=s.or.parity/=p.or.done/=nr.or. &
      bytes-pos+1/=16_8*nm*nm)error stop 'incomplete or inconsistent block'
   pol=modulo(degree+azimuth+p,2)
   do first=1,nm,32
    cols=min(32,nm-first+1)
    read(unit)tile(:,1:cols)
!$omp parallel do schedule(static) private(j,mirror,sgn,t,m,vq,op,ip,idx,z)
    do i=1,nm
     do j=first,first+cols-1
      do mirror=0,merge(1,0,s==1.or.s==2)
       sgn=1-2*mirror
       t=sgn*azimuth(i); m=sgn*azimuth(j); vq=(t-m)/6
       idx=offset(t,vq,degree(i))+degree(j)
       op=2-pol(i); ip=pol(j)
       z=tile(i,j-first+1)*phase(degree(j))
       if(mirror==1.and.pol(i)/=ip)z=-z
       ! Horizontal parity leaves one incident polarization in this row.
       ! Write its two contributions in the MSTM incident basis.
       if(size(coeff,2)==1)then
         coeff(op,1,idx)=-z
       else
         coeff(op,1,idx)=merge(z,-z,ip==1)
         coeff(op,2,idx)=-z
       endif
      enddo
     enddo
    enddo
!$omp end parallel do
   enddo
   close(unit)
  enddo
  deallocate(degree,azimuth,pol,tile)
 enddo
end subroutine
end module
program bem_so3
use bem_mstm_average
use iitm_block_input, only: read_blocks
implicit none
logical::compact,native
integer::n,nt,blk,j,cyclic,rows,l,m
integer,allocatable::counts(:)
character(4096)::file,arg,block_folder
complex(BEM_SO3_STORAGE_KIND),allocatable::tc(:,:,:,:)
real(8),allocatable::theta(:),smc(:,:,:),mueller(:,:,:)
call get_command_argument(1,arg)
if(trim(arg)=='--workspace')then
 write(*,'(A,I0)') 'shared_dm_panel ',batch
#ifdef IITM_BLAS_SO3
 write(*,'(A)') 'iitm_blocks 1'
 write(*,'(A)') 'iitm_native_max_order 300'
#endif
 stop
endif
read(arg,*)n
call get_command_argument(2,arg);read(arg,*)nt
blk=n*(n+2)
if(n<1.or.n>300.or.nt<1)error stop 'invalid order/angular count'
call get_command_argument(6,arg);read(arg,*)cyclic
if(cyclic<1)error stop "invalid symmetry order"
call get_command_argument(7,arg);compact=trim(arg)=='compact'
native=.false.
#ifdef IITM_BLAS_SO3
native=trim(arg)=='iitm-blocks'
#endif
if(n>256.and..not.native)error stop 'large analytic orders require native IITM blocks'
if(native.and.cyclic/=6)error stop 'native blocks require sixfold rotation'
if(len_trim(arg)>0.and..not.(compact.or.native))error stop 'unknown storage layout'
rows=blk
if(compact)then
 allocate(counts(0:cyclic-1));counts=0
 do l=1,n
  do m=-l,l
   counts(modulo(m,cyclic))=counts(modulo(m,cyclic))+1
  enddo
 enddo
 rows=maxval(counts)
endif
allocate(theta(nt),smc(4,4,0:2*n),mueller(4,4,nt))
call get_command_argument(3,file)
if(native)then
 block_folder=file
else
 allocate(tc(2,rows,2,blk))
open(10,file=trim(file),access='stream',form='unformatted',status='old',action='read')
read(10)tc
close(10)
endif
call get_command_argument(4,file)
open(10,file=trim(file),access='stream',form='unformatted',status='old',action='read')
read(10)theta
close(10)
if(native)then
 call coefficients(n,sm=smc,cyclic_order=cyclic,read_degree=read_blocks,input_path=block_folder,mirror_polarization=.true.)
else
 call coefficients(n,tc,smc,cyclic,compact)
endif
do j=1,nt
 call ranorienscatmatrixcalc(cos(theta(j)),smc,2*n,mueller(:,:,j))
enddo
call get_command_argument(5,file)
open(10,file=trim(file),access='stream',form='unformatted',status='replace')
write(10)mueller
close(10)
end program
