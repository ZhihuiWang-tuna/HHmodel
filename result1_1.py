import math
import random

import numpy as np
import matplotlib.pyplot as plt

data=[]
for line in open('cell.txt','r'):
    data.append(float(line[0:8]))

class Oxytocin:
    def __init__(self,G_Na=60,G_Ca=0.1,G_Dr=90,G_A=60,G_AHP=0.1,G_leak=0.1,T=1000,g=0,tau=70,input=20):
        self.input=input

        self.gNa=G_Na
        self.gCa=G_Ca
        self.gDR=G_Dr
        self.gA=G_A
        self.gAHP=G_AHP
        self.g_leak=G_leak

        #设置模型确定的参数
        self.Ena=130
        self.Ek=-105
        self.Eca=60
        self.E_leak=-36

        self.T=T
        self.dt=0.01
        self.t=np.arange(0,T,self.dt)
        self.tau=tau

        #设置各个电流的反转点位
        self.Vm_Na=38
        self.km_Na=4
        self.Vh_Na=45+g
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
        self.V[0]=data[0]
        self.h_Na[0]=1
        self.m_DR[0]=0
        self.m_A[0]=0
        self.h_A[0]=0
        self.Cr=500
        self.CSK[0]=2000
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
        return int(AP/100)

    def frequency_3AP(self):
        l = int(len(self.t_AP) / self.APs)
        t_AP = []
        for i in range(0, self.APs):
            t_AP.append(self.t_AP[i * l + int(l / 2)])
        for i in range(0, len(t_AP)):
            t_AP[i] = t_AP[i] / 100

    def half_width(self):
        for i in range(10000,20000):
            if (self.V[i]-self.V[i-1])/(self.V[i+1]-self.V[i])>10:
                print(i)

    def oxytocin(self):
        key=0 #判断是否非法或者为nan值
        self.setup(len(self.t))
        for i in range(0,len(self.t)-1):
            if i==2500:
                pass
            tau_h_Na=20/((1+np.exp((self.V[i]-1)/14))*(1+np.exp((self.V[i]+30)/34)))-0.075
            tau_m_DR = 8 / (np.exp((self.V[i] + 40) / 19) + np.exp((-self.V[i] - 40) / 20)) + 1.8
            tau_m_A = 35 / (1.1 * np.exp((self.V[i] + 43) / 17) + np.exp((-self.V[i] - 20) / 13))
            tau_h_A = 5 + 120 / (np.exp((self.V[i] + 75) / 30) + np.exp((-self.V[i] - 45) / 18))

            inf_m_Na = 1 / (1 + np.exp((-self.V[i] -self.Vm_Na+10) /self.km_Na))
            inf_h_Na = 1 / (1 + np.exp((self.V[i] +self.Vh_Na) /self.kh_Na))
            inf_m_Ca = 1 / (1 + np.exp((-self.V[i] - self.Vm_Ca) /self.km_Ca))
            inf_m_DR = 1 / (1 + np.exp((-self.V[i] -self.Vm_DR-2) /self.km_DR))
            inf_m_A = 1 / (1 + np.exp((-self.V[i] -self.Vm_A) /self.km_A))
            inf_h_A = 1 / (1 + np.exp((self.V[i] + self.Vh_A) / self.kh_A))
            inf_q_AHP = 1 / (1 + np.exp(-1.120 - 2.508 * np.log10((self.CSK[i] - self.Cr) / 1000)))

            self.I_Na[i] = self.gNa * inf_m_Na ** 3 * self.h_Na[i] * (self.V[i] - self.Ena)
            self.I_Ca[i] = self.gCa * inf_m_Ca ** 2 * (self.V[i] -self. E_Ca[i])
            self.I_DR[i] = self.gDR * self.m_DR[i] ** 3 * (self.V[i] - self.Ek)
            self.I_A[i] = self.gA * self.m_A[i] ** 4 * self.h_A[i] * (self.V[i] - self.Ek)
            self.I_AHP[i] = self.gAHP * inf_q_AHP ** 2 * (self.V[i] - self.Ek)
            self.I_leak[i] = self.g_leak*(self.V[i]-self.E_leak)

            Vmdiff=1/self.tau*(self.input-self.I_Na[i]-self.I_Ca[i]-self.I_DR[i]-self.I_A[i]-self.I_AHP[i]-self.I_leak[i])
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
        tt = np.arange(0, len(data)) * 0.05
        print(self.V)
        label='Vh_Na='+str(self.Vh_Na)
        plt.plot(self.t,self.V,label=label)
        # plt.plot(tt,data,label='data')
        plt.xlabel('self.t/msec',fontsize=20)
        plt.ylabel('Vm/mV',fontsize=20)
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)
        plt.title('Action Potential',fontsize=20)
        return self.V
a=Oxytocin(g=-10)
a.oxytocin()
# b=Oxytocin(g=-9)
# b.oxytocin()
# b=Oxytocin(Vm_Na=32)
# b.oxytocin()
plt.legend()
plt.show()

