import numpy as np
import math
import matplotlib.pyplot as plt
AP=[0,4,7,9,11,13,14,13,14,11,12] #这是动作电位数量
# parameter=([-8.7 , -0.03, -5.98,  6.76,  0.07, -0.1 ], [ 4.37376349, -9.14652414, -9.25613362])
# parameter=[[-1.4 , -0.03,  4.23,  3.65,  0.1 , -0.08],[ 6.33261558, -9.16074173, -7.79067725]]
# parameter=[[-1.85,  0.09,  0.43,  7.21, -0.08,  0.05],[ 5.87524392, -8.9807076 , -8.23602935]]
# parameter=[[-3.15,  0.03,  1.78,  6.49, -0.09, -0.05], [ 5.34820722, -9.20630631, -8.92156546]]
class Oxytocin:
    #paramenter=[[G_Na,G_Ca,G_Dr,G_A,G_AHP.G_leak],momvent]
    def __init__(self,parameter=[[0,0,0,0,0,0],[10,-10,-10]],T=1000,input=30,g1=0,g2=0):
        self.input=input #电流输入
        self.G=parameter[0] #电导
        self.movement=parameter[1]

        self.gNa = self.G[0] + 60+g1
        self.gCa = self.G[1] + 0.11
        self.gDR = self.G[2] + 90
        self.gA = self.G[3] + 60
        self.gAHP = self.G[4] + 0.11
        self.g_leak = self.G[5] + 0.2+g2*0.1

        #设置模型确定的参数
        self.Ena=130
        self.Ek=-105
        self.Eca=60
        self.E_leak=-36

        self.T=T
        self.dt=0.01
        self.t=np.arange(0,T,self.dt)

        #设置各个电流的反转点位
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
        if int(AP/100)<2:
            return 0
        self.frequency_3AP()
        self.half_width()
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

    def half_width(self):
        V_thred=0
        for i in range(10000,20000):
            if (self.V[i]-self.V[i-1])/(self.V[i+1]-self.V[i])>10:
                V_thred=self.V[i]
        V_hw=(V_thred+self.t_AP[0])/2

    def oxytocin(self):
        key=0 #判断是否非法或者为nan值
        Iinput=0
        self.setup(len(self.t))
        for i in range(0,len(self.t)-1):
            if i == 10000:
                Iinput = self.input
            if i == 60000:
                Iinput = 0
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
        # plt.figure(1)
        # plt.plot(self.t,self.V)
        # plt.xlabel('self.t/msec')
        # plt.ylabel('Vm/mV')
        # plt.show()
        if self.AP()==0:
           return 0
APs=[0]

# parameter=[ 5.53,  0.08,  6.98,  9.38, -0.07,  0.05], [ 2.81002022, -5.89159539, -9.08744582]
parameter=[[-10, 0,  0, 0, 0, 0], [ 10,-10, -10 ]]
parameter1=[[-13.8, 0,  -4.2, 0, 0, 0], [ 10,-10, -10 ]]
# self.gNa = self.G[0] + 60
# self.gCa = self.G[1] + 0.11
# self.gDR = self.G[2] + 90
# self.gA = self.G[3] + 60
# self.gAHP = self.G[4] + 0.11
# self.g_leak = self.G[5] + 0.2
AP_3=[0]#[0,10,20,30,40,50]
AP_ALL=[0]#[0,9,15,19,24,27]
APs_3=[0]
APs_ALL=[0]
print(parameter)
amplitude1=[0]
amplitude2=[0]
for i in range(1,11):
    a=Oxytocin(parameter=parameter,input=10*i+10)
    a.oxytocin()
    APs.append(a.APs)
    amplitude1.append(a.V[a.t_AP[0]])
    if i%2==0:
        APs_3.append(a.AP_3)
        APs_ALL.append(a.AP_ALL)
APSS=[0]
for i in range(1,11):
    b=Oxytocin(parameter=parameter1,input=10*i+10)
    b.oxytocin()
    amplitude2.append(b.V[b.t_AP[0]])
    APSS.append(b.APs)
    if i%2==0:
        AP_3.append(b.AP_3)
        AP_ALL.append(b.AP_ALL)
I=np.arange(0,11)*10
I1=np.arange(0,6)*20
plt.figure(1)
plt.title('The number of AP')
plt.plot(I,APs,label='control')
plt.scatter(I,APs)
plt.plot(I,APSS,label='L21')
plt.scatter(I,APSS)
# plt.plot(I,AP,label='physology')
# plt.scatter(I,AP)
plt.legend()
plt.figure(2)
plt.title('freq_3AP')
plt.plot(I1,APs_3,label='comtrol')
plt.scatter(I1,APs_3)
plt.plot(I1,AP_3,label='L21')
plt.scatter(I1,AP_3)
plt.legend()
plt.figure(3)
plt.title('freq_ALL_AP')
plt.plot(I1,APs_ALL,label='control')
plt.scatter(I1,APs_ALL)
plt.plot(I1,AP_ALL,label='L21')
plt.scatter(I1,AP_ALL)
plt.legend()
#
c=Oxytocin(parameter=parameter,T=1000)
c.oxytocin()
d=Oxytocin(parameter=parameter1,T=1000)
d.oxytocin()
plt.figure(4)
plt.title('signal AP')
plt.plot(c.t[12000:20000],c.V[12000:20000],label='control')
plt.plot(d.t[12000:20000],d.V[12000:20000],label='L21')
plt.legend()
plt.show()
# 电导对峰值数的影响
# aps=[]
# for i in range(0,10):
#     for j in range(0,10):
#         a=Oxytocin(g1=i,g2=j)
#         a.oxytocin()
#         aps.append(a.APs)
#     APs.append(aps)
# tt=np.arange(0,21)
# # plt.figure(2)
# # plt.plot(tt,APs)
# print(aps)
# plt.plot()