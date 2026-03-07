import math
import random
import time

import numpy as np
import matplotlib.pyplot as plt

AP=[5,9,13,14,12,13]
AP_3=[10,20,30,40,50,60]
AP_ALL=[9,15,19,24,27,29]

data=[]
for line in open('cell.txt','r'):
    data.append(float(line[0:8]))

class Oxytocin:
    #paramenter=[[G_Na,G_Ca,G_Dr,G_A,G_AHP.G_leak],momvent]
    def __init__(self,parameter=[[60,0.1,50,60,0.1,0.1],[10,-10,-10]],T=1000,input=40):
        self.input=input
        self.G=parameter[0]
        self.movement=parameter[1]

        self.gNa=(self.G[0]+1)*60
        self.gCa=(self.G[1]+1)*0.11
        self.gDR=(self.G[2]+1)*90
        self.gA=(self.G[3]+1)*60
        self.gAHP=(self.G[4]+1)*0.11
        self.g_leak=(self.G[5]+1)*0.2

        #设置模型确定的参数
        self.Ena=130
        self.Ek=-105
        self.Eca=60
        self.E_leak=-36

        self.T=T
        self.dt=0.01
        self.t=np.arange(0,T,self.dt)

        #设置各个门控参数的半反转点位
        self.Vm_Na=38
        self.km_Na=4
        self.Vh_Na=45
        self.kh_Na=2
        self.Vm_Ca=-10
        self.km_Ca=7
        self.Vm_DR=-2
        self.km_DR=11
        self.Vm_A=45
        self.km_A=11
        self.Vh_A=80
        self.kh_A=6.5

    #初始化数组，l为运行时间总长度
    def setup(self,l):
        #激活函数的值
        self.n=np.zeros(l)
        self.m_Na=np.zeros(l)
        self.h_Na=np.zeros(l)

        self.m_Ca=np.zeros(l)

        self.m_DR=np.zeros(l)

        self.m_A=np.zeros(l)
        self.h_A=np.zeros(l)

        self.q_inf=np.zeros(l)

        self.E_Ca = np.zeros(l)

        #电流的值
        self.I_Na=np.zeros(l)
        self.I_Ca=np.zeros(l)
        self.I_AHP=np.zeros(l)
        self.I_DR=np.zeros(l)
        self.I_A=np.zeros(l)
        self.I_leak=np.zeros(l)
        self.V=np.zeros(l)

        self.CSK=np.zeros(l)
        self.Ci=np.zeros(l)
        #赋初始值
        self.V[0]=-50
        self.h_Na[0]=1
        self.m_DR[0]=0
        self.m_A[0]=0
        self.h_A[0]=0
        self.Cr=500
        self.CSK[0]=2000

    #计算峰值点个数
    def AP(self):
        #计算AP的方法
        t_AP=[]
        AP=0
        for i in range(10000,60000):
            if self.V[i]-self.V[i-100]>=0 and self.V[i+100]-self.V[i]<=0 and self.V[i]>20:
                AP=AP+1
                t_AP.append(i)
        self.t_AP=t_AP
        self.APs=int(AP/100)
        if int(AP/100)<3:
            return 0
        self.frequency_3AP()
        return int(AP/100)

    def frequency_3AP(self):
        l=int(len(self.t_AP)/self.APs)
        t_AP=[]
        for i in range(0,self.APs):
            t_AP.append(self.t_AP[i*l+int(l/2)])
        for i in range(0,len(t_AP)):
            t_AP[i]=t_AP[i]/100

        #计算前三个的频率
        self.AP_3=2000/(t_AP[2]-t_AP[0])
        self.AP_ALL=self.APs*1000/(t_AP[len(t_AP)-1]-t_AP[0])
    def oxytocin(self):
        key=0 #判断是否非法或者为nan值
        Iinput=0
        self.setup(len(self.t))
        for i in range(0,len(self.t)-1):
            if i==10000:
                Iinput=self.input
            if i==60000:
                Iinput=0
            tau_h_Na=20/((1+np.exp((self.V[i]-1)/14))*(1+np.exp((self.V[i]+30)/34)))-0.075
            tau_m_DR = 8 / (np.exp((self.V[i] + 40) / 19) + np.exp((-self.V[i] - 40) / 20)) + 1.8
            tau_m_A = 35 / (1.1 * np.exp((self.V[i] + 43) / 17) + np.exp((-self.V[i] - 20) / 13))
            tau_h_A = 5 + 120 / (np.exp((self.V[i] + 75) / 30) + np.exp((-self.V[i] - 45) / 18))

            inf_m_Na = 1 / (1 + np.exp((-self.V[i] -self.Vm_Na+self.movement[0]) /self.km_Na))
            inf_h_Na = 1 / (1 + np.exp((self.V[i] +self.Vh_Na+self.movement[1]) /self.kh_Na))
            inf_m_Ca = 1 / (1 + np.exp((-self.V[i] - self.Vm_Ca) /self.km_Ca))
            inf_m_DR = 1 / (1 + np.exp((-self.V[i] -self.Vm_DR+self.movement[2]) /self.km_DR))
            inf_m_A = 1 / (1 + np.exp((-self.V[i] -self.Vm_A) /self.km_A))
            inf_h_A = 1 / (1 + np.exp((self.V[i] + self.Vh_A) / self.kh_A))
            inf_q_AHP = 1 / (1 + np.exp(-1.120 - 2.508 * np.log10((self.CSK[i] - self.Cr) / 1000)))

            self.I_Na[i] = self.gNa * inf_m_Na ** 3 * self.h_Na[i] * (self.V[i] - self.Ena)
            self.I_Ca[i] = self.gCa * inf_m_Ca ** 2 * (self.V[i] -self. E_Ca[i])
            self.I_DR[i] = self.gDR * self.m_DR[i] ** 3 * (self.V[i] - self.Ek)
            self.I_A[i] = self.gA * self.m_A[i] ** 4 * self.h_A[i] * (self.V[i] - self.Ek)
            self.I_AHP[i] = self.gAHP * inf_q_AHP ** 2 * (self.V[i] - self.Ek)
            self.I_leak[i] = self.g_leak*(self.V[i]-self.E_leak)

            Vmdiff=1/73*(Iinput-self.I_Na[i]-self.I_Ca[i]-self.I_DR[i]-self.I_A[i]-self.I_AHP[i]-self.I_leak[i])
            hNadiff=(inf_h_Na-self.h_Na[i])/tau_h_Na
            mDRdiff=(inf_m_DR-self.m_DR[i])/tau_m_DR
            mAdiff = (inf_m_A - self.m_A[i]) / tau_m_A
            hAdiff = (inf_h_A - self.h_A[i]) / tau_h_A
            CSKdiff = -1.6 * self.I_Ca[i] - 1 / 656 * (self.CSK[i] - self.Cr)

            self.V[i+1]=Vmdiff*self.dt+self.V[i]
            self.h_Na[i + 1] = hNadiff * self.dt + self.h_Na[i]
            self.m_DR[i + 1] = mDRdiff * self.dt + self.m_DR[i]
            self.m_A[i + 1] = mAdiff * self.dt + self.m_A[i]
            self.h_A[i + 1] = hAdiff * self.dt + self.h_A[i]
            self.CSK[i + 1] = CSKdiff * self.dt + self.CSK[i]
            if math.isnan(self.V[i+1]) or self.V[i+1]>200:
                print('error')
                key=0;
                break
        # tt = np.arange(0, len(data)) * 0.05
        plt.plot(self.t,self.V,label='Vm')
        # plt.plot(tt,data,label='data')
        # plt.xlabel('self.t/msec')
        # plt.ylabel('Vm/mV')
        plt.pause(0.01)  # 暂停0.01秒
        plt.ioff()  # 关闭画图的窗口
        plt.clf()
        if self.AP()==0:
            return 0
        return [self.APs,self.AP_3,self.AP_ALL]
# a=Oxytocin(input=40)
# a.oxytocin()



'''
遗传算法
接收输入的参数范围
编码
计算适应度
迭代
'''
class GA:
    def __init__(self,T,Pc,Pm,N,Parameter,key):
        self.T=T #迭代次数
        self.Pc=Pc #交叉率
        self.Pm=Pm #变异率
        self.N=N   #种群个体数
        self.Parameter=Parameter #传入的参数
        self.key=key #目标值
    def encode(self,P):#P是个体[[[],[]],]
        encode_P=[]     #存储所有个体的编码
        a=np.zeros(16)   #存储单个编码，过渡
        for i in P:    #遍历所有个体
            encode_solo = []  # 单个个体的编码
            for j in i: #遍历每个个体的参数第一层
                encode_first=[] #存储第一层的编码数组
                for k in j:
                    k=k*100
                    for m in range(0,16):   #循环编码
                        c = 2 ** (15 - i)
                        a[i] = int(j / c)
                        k = k - 2 ** (15 - i) * a[i]
                    encode_first.append(a)
                encode_solo.append(a)
            encode_P.append(encode_solo)
        return encode_P #返回编码后的值

    def decode(self,encode_P):  #解码函数
        decode_P=[]            #存储解码后的数值
        for i in encode_P:                          #遍历所有个体数组
            decode_first = []
            for j in i:                             #打开个体的第一层
                decode_second=[]                    #存储第二层的数组，j1,j2
                for k in j:                         #打开第二层循环,k是最里面的数
                    value=0                         #记录解码后的值
                    for m in range(0,16):           #解码
                        value=value+i[j]*2**j   #解码

                    decode_second.append(value/100)
                decode_first.append(decode_second)
            decode_P.append(decode_first)
        return decode_P                             #返回解码后的值


    def Cross(self,father,mum):  #交叉函数,member1代表父一代，member2代表子一代
        #单点交叉，8位二进制数，任选位置，任选长度
        i=random.randint(0,7) #交叉的起始位点
        j=random.randint(i,7-i) #交叉的位数
        father1=father          #父代复制
        mum1=mum                #母代复制
        for k in range(i,i+j):  #位点交换
            father1[k]=mum[k]
            mum1[k]=father[k]

        return father1,mum1      #返回交换好的

    def mutation(self,gene):
        a=random.randint(0,7)           #变异的位点
        b=random.randint(a,7-a)         #变异的个数
        for i in range(a,a+b):          #遍历变异
            gene[i]=int(not gene[i])    #取反

        return gene                     #返回变异好的值

    def choose(self,fitness,P):         #进行选择，P是传入的适应度数组
        New=[] #存储新的一代
        Sum=sum(fitness) #轮盘赌总数
        for i in range(0,self.N):
            Problility=random.random()#轮盘赌随机数
            for j in range(0,len(fitness)):
                if   sum(fitness[0:j])/Sum>Problility:  #归一化筛选
                        New.append(P[j])           #添加筛选的
        return New #返回新个体
    def fitness(self,P):            #计算适应度
        fitness=np.zeros(len(P))
        Number=[]
        i=0
        ccc=0
        while(i<len(P)): #个体适应度计算
            for j in range(1,7): #七个电流值
                a=Oxytocin(parameter=P[i],input=20*j)
                cc=a.oxytocin()
                if cc==0:
                    P[i]=self.make()
                    ccc=0
                    break
                else:
                    ccc=1
                    Number.append(cc)
            if ccc==0:
                continue
            for k in range(0,6): #但实际上k应该为5,电流值的个数
                print(k)
                fitness[i]=2*(Number[k][0]-AP[k])+(Number[k][1]-AP_3[k])+(Number[k][2]-AP_ALL[k])
            print(P[i])
            i=i+1
        return fitness
    def make(self):     #用于生成个体
        G = np.zeros(len(self.Parameter[0]))
        m = np.zeros(len(self.Parameter[1]))
        for j in range(0, len(G)):
            G[j] = round(random.uniform(self.G_r[j][0], self.G_r[j][1]), 2)  # 生成保存小数点后两位的小数
        for k in range(0, len(m)):
            m[k] = round(random.uniform(self.m_r[k][0], self.m_r[k][1]),2)
        return [G,m]
    def main(self):
        #生成第一代
        self.G_r=self.Parameter[0]
        self.m_r=self.Parameter[1]
        P=[]
        for i in range(0,self.T):       #这是生成的个体数量
            P.append(self.make())
        #第一代编码
        fitness=self.fitness(P)
        encode_P=self.encode(P)

        for i in range(0,self.T):   #迭代T代
            P=self.choose(fitness,encode_P)#选择
            P_c=[]
            for j in range(0,len(P)/2): #交叉
                num1=random.randint(0,len(P))
                father=P[num1]
                P.pop(num1)
                num2=random.randint(0,len(P))
                mum=P[num2]
                P.pop(num2)
                if random.random()>self.Pc:
                    P_c.append(self.Cross(father,mum))
                else:
                    P_c.append(father,mum)

            for k in range(0,len(P_c)): #变异
                if random.random()>self.Pm:
                    P_c[k]=self.mutation(P_c[k])

            decode_P=self.decode(P_c)

            fitness=self.fitness(decode_P)  #计算适应度

            if min(fitness)<self.key:
                break
            print(decode_P)
            encode_P=self.encode(decode_P)

#T,Pc,Pm,N,Parameter,key
#paramenter=[[G_Na,G_Ca,G_Dr,G_A,G_AHP.G_leak],momvent]
# [60,0.1,50,60,0.1,0.1]
A=GA(T=100,Pc=0.3,Pm=0.1,N=100,Parameter=[[[-0.1,0.1],[-0.1,0.1],[-0.1,0.1],[-0.1,0.1],[-0.1,0.1],[-0.1,0.1]],[[-10,10],[-10,10],[-10,10]]],key=100)
A.main()