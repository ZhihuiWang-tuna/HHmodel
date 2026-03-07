import numpy as np
import matplotlib.pyplot as plt

Vm=np.arange(-100,100,0.1)
l=len(Vm)
inf_m_Na=np.zeros(l)
inf_m_Na1=np.zeros(l)
inf_h_Na=np.zeros(l)
inf_m_Ca=np.zeros(l)
inf_m_DR=np.zeros(l)
inf_m_A=np.zeros(l)
inf_h_A=np.zeros(l)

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

for i in range(0,len(Vm)):
    inf_m_Na[i]=1/(1+np.exp((-Vm[i]-Vm_Na)/km_Na))
    inf_m_Na1[i] = 1 / (1 + np.exp((-Vm[i] - (Vm_Na-6)) / km_Na))
    # inf_h_Na[i]=1/(1+np.exp((Vm[i]+Vh_Na)/kh_Na))
    # inf_m_Ca[i]=1/(1+np.exp((-Vm[i]-Vm_Ca)/km_Ca))
    # inf_m_DR[i]=1/(1+np.exp((-Vm[i]-Vm_DR)/km_DR))
    # inf_m_A[i]=1/(1+np.exp((-Vm[i]-Vm_A)/km_A))
    # inf_h_A[i]=1/(1+np.exp((Vm[i]+Vh_A-50)/kh_A))

# plt.subplot(221)
# plt.title('Na')
# plt.plot(Vm,inf_m_Na,label='m_Na')
# plt.plot(Vm,inf_h_Na,label='h_Na')
# plt.subplot(222)
# plt.title('DR')
# plt.plot(Vm,inf_m_DR,label='mDR')
# plt.subplot(223)
# plt.title('Ca')
# plt.plot(Vm,inf_m_Ca,label='m_Ca')
# plt.subplot(224)
# plt.title('A')
# plt.plot(Vm,inf_m_A,label='m_A')
# plt.plot(Vm,inf_h_A,label='h_A')
# plt.show()

plt.xlabel('V/mV',fontsize=20)
plt.title('m∞',fontsize=20)
plt.plot(Vm,inf_m_Na,label='inf_m_Na=38')
plt.plot(Vm,inf_m_Na1,label='inf_m_Na=32')
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend()
plt.show()