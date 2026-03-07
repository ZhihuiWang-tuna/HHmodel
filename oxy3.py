#coding:gbk
import numpy as np
import matplotlib.pyplot as plt


T=1000 #运行时间
dt=0.01 #步长
t=np.arange(0,T,dt)
#总电流变化

##模型参数
Cell=1.0 #电导
g_Na_max=14
g_Ca_max=0.1
g_DR_max=14
g_A_max=14
g_AHP_max=0.18
g_Na_leak=0.018
g_K_leak=0.066
Vm_Na=38
km_Na=4
Vh_Na=45
kh_Na=2
Vm_Ca=-10
km_Ca=7
Vm_DR=-2
km_DR=11
Vm_A=45
km_A=11
Vh_A=80
kh_A=6.5

tau_p_C=1.22
tau_m_SOR=260
tau_Ci=2300
tau_BK=1
tau_SK=656
alpha_i=1.4
alpha_BK=100
alpha_SK=1.6

E_Na=50
E_K=-96

#初始化数据
m_Ca=np.zeros(len(t))
E_Ca=np.zeros(len(t))
hNa=np.zeros(len(t))
mDR=np.zeros(len(t))
mA=np.zeros(len(t))
hA=np.zeros(len(t))
mSOR=np.zeros(len(t))
pC=np.zeros(len(t))

INa=np.zeros(len(t))
ICa=np.zeros(len(t))
IDR=np.zeros(len(t))
IA=np.zeros(len(t))
ISOR=np.zeros(len(t))
IAHP=np.zeros(len(t))
Ic=np.zeros(len(t))


Vm=np.zeros(len(t))
g_k=np.zeros(len(t))
g_na=np.zeros(len(t))
g_DR=np.zeros(len(t))
Ci=np.zeros(len(t))
CBK=np.zeros(len(t))
CSK=np.zeros(len(t))


Vm[0]=-65.73;
hNa[0]= 0.1;
mDR[0] = 0.0;
Iext =0;
mA[0] = 0.132;
hA[0] = 0.1;
mCa = 0;
Cr = 113;
CSK[0] = 113;

for i in range(0,len(t)-1):
    if i==10000:
        Iext=4
    if i==50000:
        Iext=0
    #几个变量的方程
    tau_h_Na=20/((1+np.exp((Vm[i]-1)/14))*(1+np.exp((Vm[i]+30)/34)))-0.075
    tau_m_DR=8/(np.exp((Vm[i]+40)/19)+np.exp((-Vm[i]-40)/20))+1.8
    tau_m_A=35/(1.1*np.exp((Vm[i]+43)/17)+np.exp((-Vm[i]-20)/13))
    tau_h_A=5+120/(np.exp((Vm[i]+75)/30)+np.exp((-Vm[i]-45)/18))
    E_Ca[i]=30

    inf_m_Na=1/(1+np.exp((-Vm[i]-Vm_Na)/km_Na))
    inf_h_Na=1/(1+np.exp((Vm[i]+Vh_Na)/kh_Na))
    inf_m_Ca=1/(1+np.exp((-Vm[i]-Vm_Ca)/km_Ca))
    inf_m_DR=1/(1+np.exp((-Vm[i]-Vm_DR)/km_DR))
    inf_m_A=1/(1+np.exp((-Vm[i]-Vm_A)/km_A))
    inf_h_A=1/(1+np.exp((Vm[i]+Vh_A)/kh_A))
    inf_q_AHP=1/(1+np.exp(-1.120-2.508*np.log10((CSK[i]-Cr)/1000)))



    INa[i]=g_Na_max*inf_m_Na**3*hNa[i]*(Vm[i]-E_Na)
    ICa[i]=g_Ca_max*inf_m_Ca**2*(Vm[i]-E_Ca[i])
    IDR[i]=g_DR_max*mDR[i]**3*(Vm[i]-E_K)
    IA[i]=g_A_max*mA[i]**4*hA[i]*(Vm[i]-E_K)
    IAHP[i]=g_AHP_max*inf_q_AHP**2*(Vm[i]-E_K)
    Ileak =  g_Na_leak* (Vm[i] - E_Na) + g_K_leak * (Vm[i] - E_K)

    Vmdiff = 1 / Cell * (Iext - INa[i] - ICa[i] - IDR[i] - IA[i] - Ic[i] - IAHP[i] - ISOR[i] - Ileak)
    hNadiff=(inf_h_Na-hNa[i])/tau_h_Na
    mDRdiff = (inf_m_DR - mDR[i]) / tau_m_DR
    mAdiff=(inf_m_A-mA[i])/tau_m_A
    hAdiff=(inf_h_A-hA[i])/tau_h_A
    CSKdiff=-1.6*ICa[i]-1/656*(CSK[i]-Cr)

    Vm[i+1]=Vmdiff*0.01+Vm[i]
    hNa[i+1]=hNadiff*0.01+hNa[i]
    mDR[i+1]=mDRdiff*0.01+mDR[i]
    mA[i+1]=mAdiff*0.01+mA[i]
    hA[i+1]=hAdiff*0.01+hA[i]
    CSK[i+1]=CSKdiff*0.01+CSK[i]

for i in range(0,len(Vm)):
    print(Vm[i])
print(len(Vm))
#读取原始数据
plt.figure(1)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.title('Vm',fontsize=20)
plt.plot(t,Vm,label='Vm')
plt.xlabel('t/msec',fontsize=20)
plt.ylabel('Vm/mV',fontsize=20)
#plt.figure(2)
#plt.plot(t,data,label='data')
#plt.plot(t,INa.min()*Vm/Vm.max())
#plt.plot(t,INa)
#plt.plot(t,INa.min()*M/M.max())
#plt.title("action potential")
#plt.legend(['Vm','I_Na','m^4'])
#plt.figure(2)
#plt.plot(t,INa)
#plt.title("Na current")
#plt.figure(3)
#plt.plot(t,IK)
#plt.title("K current")
#plt.figure(2)
#plt.plot(Vm,h)
#plt.title('h')
plt.show()
