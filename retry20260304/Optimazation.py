import numpy
import math
'''
遗传算法
接受输入参数范围
编码
计算适应度
迭代
'''
class GA:
    def __init(self,T,Pc,Pm,N,Parameter,key):
        self.T=T    #迭代次数
        self.Pc=Pc  #交叉率
        self.Pm=Pm  #变异率
        self.N=N    #种群个体数
        self.Parameter=Parameter #传入的参数
        self.key=key #目标值
    def encode(self,P): #P是个体[[[]]]
        encode_P=[] #存储所有个体的编码
        a=np.zeros(16) #存储单个编码，过渡
        for i in P: #遍历所有个体
            encode_solo=[] #单个个体的编码
            for j in i: #遍历每个个体的参数第一层
                encode_first=[] #存储第一层的编码数组
                for k in j:
                    k=k*100
                    for m in range(0,16): #循环编码
                        c=2**(15-i)
                        a[i]=int(j/c)
                        k=k-2**(15-i)*a[i]
                    encode_first.append(a)
                encode_solo.append(a)
            encode_P.append(encode_solo)
        return encode_P#返回编码后的值

    def decode(self,encode_P): #解码函数
        decode_P=[] #存储解码后的数值
        for i in encode_P: #遍历所有个体数组
            pass
