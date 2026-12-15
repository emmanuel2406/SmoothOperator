import re
s=open("t5.py").read()
s=s.replace('''for name in ("cp","co"):
    x=np.array([c[name] for c in cells]); y=np.array([c["Lpk"] for c in cells])''','''for name in ("cp","co"):
    x=np.array([c[name] for c in cells]); y=np.array([c["Lpk"] for c in cells]); msk=np.isfinite(x); x=x[msk]; y=y[msk]''')
open("t5.py","w").write(s)
