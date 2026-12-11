import math, numpy as np
from scipy.special import ndtr
SQ2PI=math.sqrt(2*math.pi)
def C_of(M,c):
    q=math.exp(-4*M*M/(c*c)); return (M*M-q)/(1-q)**2+1/(1-q)
def J_gamma(M,c,R,kap,Gam=1.0):
    D=2*M*(M-R-kap-1)
    if D<=0: return math.inf
    return 2*Gam*C_of(M,c)*c*c/D*math.exp(-D/(c*c))
def certificate(c,m,al=0.30,be=0.95,bg=0.97,T=1.20,B=1.00,N=0.15):
    Phi=ndtr; M=m-1
    qL=lambda t: Phi(t+1-2/m)+Phi(t-1)-1
    qU=lambda t: Phi(t+1)+Phi(t-1+2/m)-1
    dF=lambda M_,c_,R: 2*sum(Phi(-(2*j*M_-R-1)/c_) for j in range(1,200))
    DF=2*dF(M,1,be)+dF(M,c,c*T)
    J=J_gamma(M,c,c*T+1,1); Jf=J_gamma(M,1,bg,1)
    checks={"m>c":m>c,"bg<1-2/m":bg<1-2/m,"M>cT+3":M>c*T+3,"(33)":qL(al)>Phi(-T+1/c)+DF,"(34)":qU(al)<Phi(-B-1/c)-DF,
            "(35)":qL(be)>Phi(-N+1/c)+DF,"(36)":qU(be)<0.5-DF,"(37)":J<min(1,B-be,al-math.exp(0.5)*N,T-be),"(38)":Jf<bg-be}
    Dden=1+2*sum(math.exp(-(2*j*M-be-1)**2/2) for j in range(1,50))
    Jc=min(J,50.0); e=(T+1/c)**2/2+(1-c**-2)/2
    return all(checks.values()),checks,(be-al)/SQ2PI*math.exp(-e-Jc),2*Dden*math.exp(e+Jc)
ok,ch,p0,Lam=certificate(100,1000); print("c=100,m=1000:",ok,p0,Lam)
ok,ch,p0,Lam=certificate(30,1000); print("c=30,m=1000:",ok,p0,Lam)
# smallest c certified at m = 1e6
big=1e6
cs=np.arange(5,60,0.25); okc=[c for c in cs if certificate(c,big)[0]]; print("min c at m=1e6:",okc[0] if okc else None)
for c in (20,25,26,27,28,29,30,40,100,300):
    ms=[m for m in range(int(c)+1,3000) if certificate(c,m)[0]]
    print("c",c,"min m certified:",ms[0] if ms else None, " failing at min-1:", [k for k,v in certificate(c,(ms[0]-1) if ms else 2999)[1].items() if not v])
allmin=min((m,c) for c in np.arange(20,200,0.5) for m in range(100,260) if m>c and certificate(c,m)[0])
print("smallest certified m over c in [20,200):",allmin)
