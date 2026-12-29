def policy(o,t):
 R=o.tolist();e=R[0];C=[r for r in R[1:]if r[0]>.5]
 X,Y,U,V=e[1]*100,e[2]*100,e[3]*15,e[4]*15;D=(X*X+Y*Y)**.5;W=(U*U+V*V)**.5
 x,y=(U/W,V/W)if W>.4 else(0.,-1.)
 if 18.2<D<28.5 and X>2 and Y>3:
  i=1;b=0
  for r in C:
   p,q=r[1]*100,r[2]*100;d=(p*p+q*q)**.5
   if 10.5<d<19.2 and(p-X)**2+(q-Y)**2<400:i=0
   if(18<p<62 and-14<q<10)or(d>18 and p>14 and-15<q<14):b=1
  if i and b:return 0
 def F(p,q,u,v,s,g):
  T=16 if g and D<18.5 else 20
  for _ in range(5):
   h=s*.2;z=p*p+q*q
   if 49<z<780 and not(g and q<-17.5 and v<-2):
    w=(u*u+v*v)**.5
    if w>.3:r=z**.5;k=(T-r)*.32/r;u=.58*u+.42*(q*w/r+p*k);v=.58*v+.42*(-p*w/r+q*k)
   p+=u*h;q+=v*h
  return p,q
 def K(w,m):
  for r in C:
   p,q,u,v=r[1]*100,r[2]*100,r[3]*15,r[4]*15
   if(p-X)*x+(q-Y)*y<-5:continue
   for s in(.45,.9,1.35,1.8,2.3,2.8):
    a,b=F(X,Y,.35*U+.65*x*w,.35*V+.65*y*w,s,1);c,d=F(p,q,u,v,s,0)
    if(a-c)**2+(b-d)**2<m*m:return 1
 return 4 if K(max(2,W),10.8)else(3 if not K(min(16,W+6.5),12.2)else 1)
