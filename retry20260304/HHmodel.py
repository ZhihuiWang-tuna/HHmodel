import numpy as np
import matplotlib.pyplot as plt

class Gate:
    def __init__(self, inf_func, tau_func, x0):
        self.inf = inf_func
        self.tau = tau_func
        self.x = x0

    def step(self, V, dt):
        dx = (self.inf(V) - self.x) / self.tau(V)
        self.x += dt * dx
        return self.x

class Channel:
    def __init__(self, gbar, E, gates=None, extra_inf=None):
        self.gbar = gbar
        self.E = E
        self.gates = gates if gates is not None else {}
        self.extra_inf = extra_inf

    def conductance(self, V):
        g = self.gbar
        for name, (gate, power) in self.gates.items():
            g *= gate.x ** power
        if self.extra_inf is not None:
            g *= self.extra_inf(V)
        return g

    def current(self, V):
        return self.conductance(V) * (V - self.E)



class HH_model:
    def __init__(self,Cm=30.0,Initial=[-69.9853123603117, 0.999439610028142,0.000453598845522021,0.000112234556488220,0.0295977873620370],channel=['Na','K','leak']):
        '''
        :param Initial: 初始化数组[Cm,通道列表名称[V,h,n1,n3,Cai]]，
        Initial=[] 初始状态
        channel=[] 通道 ，默认只有Na,K,Ca
        '''
        #初始化函数
        self.dt=0.001
        self.T=1000
        self.Iapp=200
        self.Initial=Initial #默认状态,在创建模型时应该确认好初始状态
        self.Iapp=0 #默认注入电流
        self.length=int(self.T/self.dt) #总长度
        self.channel=set() #通道，目前设置为一个set，后续可以通过代码访问具体的值
        self.V = []  # 总电压
        self.I = []  # 总电流
        self.t = 1000

        #神经元参数初始化
        self.Cm=Cm

        '''
        通道设置
        '''
        #电流存储单元添加
        for i in channel:
            self.channel.add(i)

    def run(self,dt=0.001,T=1000,Iapp=200,SE=[200,600]):
        '''
        :param
        #dt=0.01: 步长，默认0.001
        #T=1000：运行时间，默认1000ms
        #Iapp：注入电流，默认200
        #SE:代表开始结束时间
        '''
        self.dt=dt
        self.T=T
        self.Iapp=Iapp
        self.length=int(T/dt)
        self.start=int(SE[0]/dt)
        self.end=int(SE[1]/dt)

        #初始化存储目录
        self.V=np.zeros(self.length)

        self.I=np.zeros(self.length)
        self.I[0:self.start]=0
        self.I[self.start:self.end]=self.Iapp
        self.I[self.end:self.length]=0

        #初始化电流存储目录
        for i in len(self.channel):
            self.channel[i]=np.zeros(self.length)


        #主运行循环
        for i in range(self.length):
            Ion=0
            for j in self.channel:
                Ion+=j
            dvdt=(self.I[i]-Ion)*self.Cm

test= HH_model()
