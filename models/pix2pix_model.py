from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import torch
from torch.utils.tensorboard.summary import image_boxes
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks
from models.vgg import Vgg16
import numpy as np
import torch
from MS_SSIM import ssim
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import math


class Pix2PixModel(BaseModel):
    def name(self):
        return 'Pix2PixModel'

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        # parser.set_defaults(dataset_mode='aligned')
        # parser.set_defaults(which_model_netG='unet_256')
        if is_train:
            parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss')

        return parser

    def initialize(self, opt):
        BaseModel.initialize(self, opt)
        self.isTrain = opt.isTrain
        # specify the training losses you want to print out. The program will call base_model.get_current_losses
        self.loss_names = ['G_GAN', 'G_L1', 'D_real', 'D_fake']
        # specify the images you want to save/display. The program will call base_model.get_current_visuals
        self.visual_names = ['real_A', 'fake_B', 'real_B']
        # specify the models you want to save to the disk. The program will call base_model.save_networks and base_model.load_networks
        if self.isTrain:
            self.model_names = ['G', 'D']
        else:  # during test time, only load Gs
            self.model_names = ['G']
        # use_gan
        self.use_gan = opt.use_GAN
        self.w_vgg = opt.w_vgg
        self.w_tv = opt.w_tv
        self.w_gan = opt.w_gan
        self.w_ss = opt.w_ss
        self.use_condition = opt.use_condition
        # load/define networks
        self.netG = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf,
                                      opt.which_model_netG, opt.norm, not opt.no_dropout, opt.init_type, self.gpu_ids)

        if self.isTrain:
            use_sigmoid = opt.no_lsgan
            if self.use_condition == 1:
                self.netD = networks.define_D(opt.input_nc + opt.output_nc, opt.ndf,
                                              opt.which_model_netD,
                                              opt.n_layers_D, opt.norm, use_sigmoid, opt.init_type, self.gpu_ids)
            else:
                self.netD = networks.define_D(opt.input_nc, opt.ndf,
                                              opt.which_model_netD,
                                              opt.n_layers_D, opt.norm, use_sigmoid, opt.init_type, self.gpu_ids)

        if self.isTrain:
            self.fake_AB_pool = ImagePool(opt.pool_size)
            # define loss functions
            if opt.which_model_netD == 'multi':
                self.criterionGAN = networks.GANLoss_multi(use_lsgan=not opt.no_lsgan).to(self.device)
            else:
                self.criterionGAN = networks.GANLoss(use_lsgan=opt.no_lsgan).to(self.device)  #原本是use_lsgan=not opt.no_lsgan
            self.criterionL1 = torch.nn.L1Loss()

            # load vgg network
            self.vgg = Vgg16().type(torch.cuda.FloatTensor)

            # initialize optimizers
            self.optimizers = []
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(),
                                                lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
        # print('---------- Networks initialized -------------')
        # print('------------G-------------------')
        # networks.print_network(self.netG)
        # if self.isTrain:
        #     print('------------D-------------------')
        #     networks.print_network(self.netD)


    def set_input(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']


    def forward(self):
        self.fake_B = self.netG(self.real_A)

    def backward_D(self):
        # Fake
        # stop backprop to the generator by detaching fake_B
        if self.use_condition == 1:
            fake_AB = self.fake_AB_pool.query(torch.cat((self.real_A, self.fake_B), 1))
        else:
            fake_AB = self.fake_B
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)#判别器判别生成器生成出来的假图

        # Real
        if self.use_condition == 1:
            real_AB = torch.cat((self.real_A, self.real_B), 1)
        else:
            real_AB = self.real_B
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)#判别器判别真实的图片

        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5

        self.loss_D.backward()

    def backward_G(self):

        if self.use_gan == 1:

            if self.use_condition == 1:
                fake_AB = torch.cat((self.real_A, self.fake_B), 1)
            else:
                fake_AB = self.fake_B
            pred_fake = self.netD(fake_AB)
            self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        else:
            self.loss_G_GAN = 0

        # Second, G(A) = B
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B)
        # vgg loss
        self.real_B_features = self.vgg(self.real_B)
        self.fake_B_features = self.vgg(self.fake_B)
        self.loss_vgg = self.criterionL1(self.fake_B_features[1], self.real_B_features[1]) * 1 + self.criterionL1(
            self.fake_B_features[2], self.real_B_features[2]) * 1 + self.criterionL1(self.fake_B_features[3],
                                                                                     self.real_B_features[
                                                                                         3]) * 1 + self.criterionL1(
            self.fake_B_features[0], self.real_B_features[0]) * 1

        # TV loss
        diff_i = torch.sum(torch.abs(self.fake_B[:, :, :, 1:] - self.fake_B[:, :, :, :-1]))
        diff_j = torch.sum(torch.abs(self.fake_B[:, :, 1:, :] - self.fake_B[:, :, :-1, :]))
        self.tv_loss = (diff_i + diff_j) / (256 * 256)
        # self.tv_loss = (diff_i + diff_j) / (1280 * 1024)# LLVIP

        # ssim-loss
        # set 'size_average=True' to get a scalar value as loss. see tests/tests_loss.py for more details
        X = ((self.real_B + 1) / 2)
        Y = ((self.fake_B + 1) / 2)

        self.loss_ssim = 1 - ssim(X, Y, data_range=1, size_average=True)


        self.loss_G = self.loss_G_GAN * self.w_gan + self.loss_G_L1 + self.loss_vgg * self.w_vgg + self.tv_loss * self.w_tv + self.w_ss * self.loss_ssim

        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        # update D
        if self.use_gan == 1:
            self.set_requires_grad(self.netD, True)
            self.optimizer_D.zero_grad()
            self.backward_D()
            self.optimizer_D.step()
        else:
            self.loss_D_fake = 0
            self.loss_D_real = 0

        # update G
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()

    def get_img_gen_lpips(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.fake_B = self.netG(self.real_A)
        return self.fake_B
    def get_img_label_lpips(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        return self.real_B
    def get_img_gen(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.fake_B= self.netG(self.real_A)
        return ((self.fake_B + 1) / 2)*255

    def get_img_label(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        return ((self.real_B + 1) / 2)*255

    def get_img_nir(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        return ((self.real_A + 1) / 2)*255

    def get_psnr(self, img1, img2):
        if type(img1) == torch.Tensor:
            img1 = img1.cpu().data.numpy()
        if type(img2) == torch.Tensor:
            img2 = img2.cpu().data.numpy()
        mse = np.mean((img1 / 255. - img2 / 255.) ** 2)
        if mse < 1.0e-10:
            return 100
        return peak_signal_noise_ratio(img1, img2, data_range=check_img_data_range(img1))

    def get_ssim(self, img1, img2):
        return structural_similarity(img1, img2, multichannel=(len(img1.shape) == 3),
                                     data_range=check_img_data_range(img1), channel_axis=-1)


    # def get_psnr(img1, img2):
    #     data_range = img1.max() - img1.min()  # 假设两个图像有相同的范围
    #     return peak_signal_noise_ratio(img1, img2, data_range=data_range)
    #
    # def get_ssim(img1, img2):
    #     data_range = img1.max() - img1.min()
    #     channel_axis = -1 if img1.ndim == 3 else None
    #     return structural_similarity(img1, img2, channel_axis=channel_axis, data_range=data_range)

def check_img_data_range(img):
    if img.dtype == np.uint8:
        return 255
    else:
        return 1.0
