# -*- coding: utf-8 -*-

import time
import os
import csv
import numpy as np
import cv2
import math
from tqdm import tqdm

from options.train_options import TrainOptions
from options.test_options import TestOptions
from data import CreateDataLoader
from models import create_model
from util.visualizer import Visualizer

# 设置随机种子，保证实验可复现
import torch
import random


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    setup_seed(20)

    # 解析训练和测试参数
    opt = TrainOptions().parse()
    opt2 = TestOptions().parse()


    # 加载训练和测试数据
    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    data_loader_test = CreateDataLoader(opt2)
    dataset_test = data_loader_test.load_data()

    dataset_size = len(data_loader)
    dataset_size_test = len(data_loader_test)
    print('# Training images = %d' % dataset_size)
    print('# Testing images = %d' % dataset_size_test)

    # 创建模型
    model = create_model(opt)
    model.setup(opt)
    visualizer = Visualizer(opt)

    total_steps = 0
    total_iters = 0  # 总训练步数
    best_psnr = 0


    for epoch in range(opt.epoch_count, opt.niter + opt.niter_decay + 1):

        epoch_start_time = time.time()
        iter_data_time = time.time()
        epoch_iter = 0

        # --------------- 训练部分 ---------------
        # 不显示训练集的进度条
        for i, data in enumerate(dataset):
            iter_start_time = time.time()
            if total_steps % opt.print_freq == 0:
                t_data = iter_start_time - iter_data_time

            visualizer.reset()
            total_steps += opt.batchSize
            epoch_iter += opt.batchSize
            model.set_input(data)
            model.optimize_parameters()
            total_iters += opt.batchSize

            # 定期打印损失
            if total_steps % opt.print_freq == 0:
                losses = model.get_current_losses()
                t = (time.time() - iter_start_time) / opt.batchSize
                visualizer.print_current_losses(epoch, epoch_iter, losses, t, t_data)

            iter_data_time = time.time()

        # ------------- 测试模型 -------------
        ssim_test_sum = 0
        psnr_test_sum = 0
        img_test_num = 0

        # 只在测试集上显示进度条
        with tqdm(total=len(dataset_test), ascii=True) as tt2:
            tt2.set_description(f'Testing Epoch {epoch}')
            for i, data in enumerate(dataset_test):
                img_test_num += 1
                model.set_input(data)
                model.test()
                fake = model.get_img_gen(data)

                result = np.clip(fake.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
                label = model.get_img_label(data)
                labels = np.clip(label.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)

                # 计算 SSIM 和 PSNR
                ssim_test = model.get_ssim(labels, result)
                psnr_test = model.get_psnr(labels, result)
                ssim_test_sum += ssim_test
                psnr_test_sum += psnr_test

                # 保存部分测试图像
                # if i < 100:
                #     color_img_sum2 = np.hstack([labels, result])
                #     color_img_sum2 = cv2.cvtColor(color_img_sum2, cv2.COLOR_BGR2RGB)
                #     cv2.imwrite(os.path.join(test_img_path, f"test_{epoch}_{i}.png"), color_img_sum2)

                tt2.update(1)

        ssim_test_avg = ssim_test_sum / img_test_num
        psnr_test_avg = psnr_test_sum / img_test_num

        print(f"Epoch {epoch} - Test SSIM: {ssim_test_avg:.4f}, Test PSNR: {psnr_test_avg:.4f}")
        with open('/home/user', 'a', newline='') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([epoch, ssim_test_avg, psnr_test_avg])

        # ------------- 保存模型 -------------
        if psnr_test_avg > best_psnr:
            best_psnr = psnr_test_avg
            print(f'Saving best model (Epoch {epoch}, PSNR {psnr_test_avg:.4f})')
            model.save_networks('latest')

        # if epoch == opt.niter + opt.niter_decay:
        #     print(f'Saving the latest model (epoch {epoch}, total_steps {total_steps})')
        #     model.save_networks('latest')

        if epoch <= opt.niter + opt.niter_decay:
            print(f'Saving model at end of epoch {epoch}')
            model.save_networks(epoch)

        print(
            f'End of epoch {epoch} / {opt.niter + opt.niter_decay} \t Time Taken: {time.time() - epoch_start_time:.2f} sec')

        model.update_learning_rate()
