Welcome to the ImageProcessing wiki!
https://blog.csdn.net/wenhao_ir/article/details/52046569


class MultiVideoNet(nn.Module):
    def __init__(self, block=Bottleneck, layers=[3, 4, 6, 3], class_num=10,dropout=0.5):
        super(MultiVideoNet, self).__init__()
        self.planes = 1024
        #self.ResNet = ResNetUnit(block=block, layers=layers)
        self.ResNet2_1 = ResNetUnit(block=block, layers=layers)
        #self.ResNet2_2 = ResNetUnit(block=block, layers=layers)
        self.ResNet4_1 = ResNetUnit(block=block, layers=layers)
        self.ResNet4_2 = ResNetUnit(block=block, layers=layers)
        #self.ResNet4_3 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_1 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_2 = ResNetUnit(block=block, layers=layers)
        self.ResNet8_3 = ResNetUnit(block=block, layers=layers)
        #self.ResNet8_4 = ResNetUnit(block=block, layers=layers)
        self.ResNet16_1 = ResNetUnit(block=block, layers=layers)    
        self.ResNet16_2 = ResNetUnit(block=block, layers=layers)       
        self.ResNet16_3 = ResNetUnit(block=block, layers=layers)       
        self.ResNet16_4 = ResNetUnit(block=block, layers=layers)       
        #self.ResNet16_5 = ResNetUnit(block=block, layers=layers)     
        # self.ResNet32_1 = ResNetUnit(block=block, layers=layers)    
        # self.ResNet32_2 = ResNetUnit(block=block, layers=layers)       
        # self.ResNet32_3 = ResNetUnit(block=block, layers=layers)       
        # self.ResNet32_4 = ResNetUnit(block=block, layers=layers)       
        # self.ResNet32_5 = ResNetUnit(block=block, layers=layers)   
        # self.ResNet32_6 = ResNetUnit(block=block, layers=layers)      
        self.dp = nn.Dropout(dropout)
        self.fc = nn.Linear(self.planes, class_num, bias=False)
        self.conv_fl1 = nn.Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(2,1,1), padding=(1, 1, 1), bias=False)
        self.bn_fl1 = nn.BatchNorm3d(256)

        self.conv_fl2 = nn.Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(2,1,1), padding=(1, 1, 1), bias=False)
        self.bn_fl2 = nn.BatchNorm3d(256)

        self.conv_fl3 = nn.Conv3d(256, 256, kernel_size=(3, 3, 3), stride=(2,1,1), padding=(1, 1, 1), bias=False)
        self.bn_fl3 = nn.BatchNorm3d(256)

        self.conv_fl4 = nn.Conv3d(256, 1024, kernel_size=(3, 3, 3), stride=(1,1,1), padding=(1, 1, 1), bias=False)
        self.bn_fl4 = nn.BatchNorm3d(1024)

        #self.relu = nn.ReLU(inplace=True)

    def forward(self, input):
        #fast = self.ResNet(input)
        res_layer2_1 = self.ResNet2_1(input[:, :, ::2, :, :])
        #res_layer2_2  = self.ResNet2_2(input[:, :, ::2, :, :])
        res_layer4_1  = self.ResNet4_1(input[:, :, ::4, :, :])
        res_layer4_2  = self.ResNet4_2(input[:, :, ::4, :, :])
        #res_layer4_3  = self.ResNet4_3(input[:, :, ::4, :, :])
        res_layer8_1  = self.ResNet8_1(input[:, :, ::8, :, :])
        res_layer8_2  = self.ResNet8_2(input[:, :, ::8, :, :])
        res_layer8_3  = self.ResNet8_3(input[:, :, ::8, :, :])
        #res_layer8_4  = self.ResNet8_4(input[:, :, ::8, :, :])
        res_layer16_1  = self.ResNet16_1(input[:, :, ::16, :, :])
        res_layer16_2  = self.ResNet16_2(input[:, :, ::16, :, :])
        res_layer16_3  = self.ResNet16_3(input[:, :, ::16, :, :])
        res_layer16_4  = self.ResNet16_4(input[:, :, ::16, :, :])

        # x = torch.cat([res_layer4_1, res_layer4_2],dim=2)
        # y = torch.cat([res_layer8_1, res_layer8_2, res_layer8_3],dim=2)
        # z = torch.cat([res_layer16_1, res_layer16_2, res_layer16_3, res_layer16_4],dim=2)
        # t = torch.cat([y, z],dim=2)

        x = res_layer4_1 + res_layer4_2
        y = res_layer8_1 + res_layer8_2 + res_layer8_3
        z = res_layer16_1 + res_layer16_2 + res_layer16_3 + res_layer16_4

        # print("res_layer2_1",res_layer2_1.size())
        # print("x",x.size())
        # print("y",y.size())
        # print("z",z.size())

        res_layer2_1 = self.conv_fl1(res_layer2_1)
        res_layer2_1 = self.bn_fl1(res_layer2_1)
        #res_layer2_1 = self.relu(res_layer2_1)

        # print("res_layer2_1",res_layer2_1.size())

        x = res_layer2_1+x
        x = self.conv_fl2(x)
        x = self.bn_fl2(x)
        #x = self.relu(x)

        # print("x",x.size())

        y = x +y
        y = self.conv_fl3(y)
        y = self.bn_fl3(y)
        #y = self.relu(y)
        # print("y",y.size())

        z = y + z


        t = self.conv_fl4(z)
        t = self.bn_fl4(t)
        #t = self.relu(t)
        # print("t",t.size())
        t = nn.AdaptiveAvgPool3d(1)(t)
        # print("t",t.size())
        t = t.view(-1, t.size(1))
        # print("t",t.size())
        t = self.dp(t)
        # print("t",t.size())
        t = self.fc(t)
        # print("t",t.size())

        return t