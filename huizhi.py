import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
sns.set(font_scale=1.5)

a=[8, 8, 9, 9, 9, 9, 9, 10, 10, 10, 8, 8, 9, 9, 9, 9, 9, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10]
print(len(a))
m={}
for i in range(0,10):
    b=[]
    for j in range(0,10):
        b.append(a[i*10+j])
    m[str(i)]=b
m=pd.DataFrame(m)
sns.heatmap(data=m,vmin=8,vmax=10)
plt.show()

print(m)