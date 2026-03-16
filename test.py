
import os
from options.test_options import TestOptions
from data import CreateDataLoader
from models import create_model
from util.visualizer import save_images
from util import html
import csv

import cv2
import numpy as np
from tqdm import tqdm

from data import CreateDataLoader
from models import create_model
from options.test_options import TestOptions


if __name__ == '__main__':
    opt = TestOptions().parse()
    opt.nThreads = 1  # test code only supports nThreads = 1
    opt.batchSize = 1  # test code only supports batchSize = 1
    opt.serial_batches = True  # no shuffle
    opt.no_flip = True  # no flip
    opt.display_id = -1  # no visdom display
    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    model = create_model(opt)
    print(model.get_image_paths)
    model.setup(opt)
    ssim_test_sum = 0
    psnr_test_sum = 0
    img_test_num = 0
    # create website
    # web_dir = os.path.join(opt.results_dir, opt.name, '%s_%s' % (opt.phase, opt.which_epoch))
    # webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.which_epoch))

    with tqdm(total=len(dataset), ascii=True) as tt2:
        tt2.set_description('cal Test')
        for i, data in enumerate(dataset):
            # if i >= opt.how_many:
            #     break
            img_test_num = img_test_num + 1
            model.set_input(data)
            model.test()#  在test函数中有forward函数，在pix2pix_model文件中实现了对forward函数的重写  def forward(self): self.fake_B = self.netG(self.real_A)

            # visuals = model.get_current_visuals()#方法返回 visual_ret 字典，这个字典包含了当前模型的所有视觉输出 包括['real_A', 'fake_B', 'real_B']
            # img_path = model.get_image_paths()
            #
            # print('processing (%04d)-th image... %s' % (i, img_path))
            # save_images(webpage, visuals, img_path, aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)

            fake = model.get_img_gen(data)
            # result=trans(fake.cpu().data.numpy())
            result = np.clip(fake.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)  # fake B



            label = model.get_img_label(data)  # real B
            # labels=trans(label.cpu().data.numpy())
            labels = np.clip(label.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)

            nir = model.get_img_nir(data)
            nir = np.clip(nir.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)

            # labels = np.clip(label.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
            ssim_test = model.get_ssim(labels, result)
            psnr_test = model.get_psnr(labels, result)
            ssim_test_sum = ssim_test_sum + ssim_test
            psnr_test_sum = psnr_test_sum + psnr_test


            tt2.update(1)

        ssim_test_avg = ssim_test_sum / img_test_num
        psnr_test_avg = psnr_test_sum / img_test_num
        print("TestSSIM:")
        print(ssim_test_avg)
        print("TestPSNR:")
        print(psnr_test_avg)
