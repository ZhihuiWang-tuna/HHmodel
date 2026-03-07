import numpy as np
a=591643540
b=np.zeros(30)
for i in range(0,30):
    c=2**(29-i)
    print(c)
    b[i]=int(a/c)
    a=a-2**(29-i)*b[i]
print(b)

c=0
for i in range(0,8):
    c=c+b[i]*2**i

print(np.zeros(3))
