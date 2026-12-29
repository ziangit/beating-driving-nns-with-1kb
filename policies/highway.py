Z=[];C=lambda x:min(2,max(0,round(x)))
def policy(o,t):
 (*_,Y,U,W),*H=o.tolist();Y*=3;U*=80;W*=20;D=[(x*200,y:=Y+q*3,U+u*80,C(y+.45*(W+v*20)))for a,x,q,u,v in H if a];D+=[x for x in Z*(t>0<len(D)-3)if x[0]>max(abs(p)for p,*_ in D)+3];E=lambda p,y,k=0:min([60+300*k]+[x+12*w*k-p for x,_,w,T in D if T==y and x+2*w*k>p-4*k])
 def F(x,y,v,d,l,z):
  P=-9e9,-4
  for a in(4,0,2,1,3)[:5-(z&2)]:
   if-1<(n:=l+(h:=(a<3)*(a-1)))<3 and h*(l-y)<.5:
    k=C(v/5-4+(a==3)-(a>3))*(z<2);X,I,G,O,u,m=x,y,v,d,z,99
    for _ in[0]*(5+z//2*3):
     u+=.2;O=.4*O+n-I;X+=G*.2;I+=O*.2;G+=(20+5*k-G)/3
     for p,q,w,T in D:
      if abs(T+(q-T)*.64**u-I)<.56+.14*abs(O):g=p+w*u-X;m=min(m,abs(g-.5)-6-(g>0<G-w)*(G-w)*.12)
    if m>=0<z-1:return-.3*h*h,0
    P=max(P,(m*99-9**(6-z)if m<0 else.04*G+.012*n-h*h*(.04+1.5*any(abs(T-n)==1 and E(p,T)+5<E(p,n)and-5<p+w*z-x<8+2*(G-w)for p,_,w,T in D))+z*E(X,n,1)*.005+.95*F(X,I,G,O,n,z+1)[0],-a))
  return P
 Z[:]=[(p+w-U,T,w,T)for p,_,w,T in D[:4]];return-F(0,Y,U,W,C(Y),0)[1]