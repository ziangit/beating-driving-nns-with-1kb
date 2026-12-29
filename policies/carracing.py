Z=[0]*4;M,N,A=max,min,abs
def policy(o,t):
 if t<32:g=.7*(t>14);Z[:]=.995*Z[0]*(t>0)+1.45*g,0,0,1;return 0,g,0
 v,p,h,d=Z;Q=o[65:10:-3,::2,1].tolist();X=[];a=48;u=e=k=L=0;R=94
 for r in Q:
  S=[];s=-1;i=0
  for g in r+[0]:
   if 78<g<138:s=[s,i][s<0]
   elif~s:S+=[(s,i-2)]*(i-s>3);s=-1
   i+=2
  O=[(l,y)for l,y in S if 1-u or l-4<=a<=y+4 or l<=R+2 and L-2<=y]
  if O:L,R=N(O,key=lambda x:[M(0,x[0]-48,48-x[1]),A(sum(x)-2*a)][u]);u=1;a=(L+R)/2;e=e or k*((R>91)-(L<3));X+=[a]
  elif u:break
  k=1
 if n:=len(X):c=X[0];H=n>1 and(.55*(X[I:=N(5,n-1)]-c)/I+.45*(X[J:=N(11,n-1)]-c)/J)/3;z=X[-1]-c;d=e or(z>6)-(z<-6)or(c>56)-(c<40)or d;w=.95*H+1.2*(c-48)/(21+.28*v)+H-h+e*M(0,14-n)*.045;h=H;s=M(-1,N(1,.82*w+.18*p));G=150<Q[0][24]<245;T=[M(26.5,68.2-.83*M(M(X)-c,c-N(X))-2.48*M(0,18-n)-.65*A(c-48)),26][G];E=v-T;b=N(.9,.065*E)*(E>2);g=(E<-.5)*N(.88,.14-.065*E)*M(.25,1-.58*A(s));D=.995-.025*G-.01*A(s)-.026*s*s
 else:s=.8*d;b=.75*(v>20);g=.3*(v<17);D=.96
 Z[:]=M(0,D*v+1.45*g-4.27*b),s,h,d;return s,g,b