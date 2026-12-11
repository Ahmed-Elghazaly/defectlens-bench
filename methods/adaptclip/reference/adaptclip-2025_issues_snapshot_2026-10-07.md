# GitHub issues and pull requests of gaobb/AdaptCLIP

Fetched 2026-10-07 (UTC) with `gh api` (all states): 20 issues, 0 pull requests, 42 comments.
Posters are shown by their role in the repository (author_association), not by name; post text may still contain names or e-mail addresses, which notes must not copy. User reports are evidence, not fact.

## #1 When the code be available?
issue · closed (completed) · opened 2025-05-16 by NONE · closed 2025-05-19

(no text)

### comment · OWNER · 2025-05-17

@IceIce1ce Thanks for your attention.

The AdaptCLIP code may take some time to release, but the AdaptCLIP demo will be deployed on Huggingface as soon as possible, and you are welcome to try it.

### comment · NONE · 2025-05-19

Thanks for your information.

### comment · OWNER · 2025-12-15

@IceIce1ce pre-trained model, training and testing code have been released.

### comment · NONE · 2025-12-15

Thank author. Congratulations on your AAAI paper.

## #2 Release AdaptCLIP on Hugging Face
issue · open · opened 2025-05-16 by NONE

Hi @gaobb 🤗

I'm Niels and work as part of the open-source team at Hugging Face. I discovered your work through Hugging Face's daily papers as yours got featured: https://huggingface.co/papers/2505.09926.
The paper page lets people discuss about your paper and lets them find artifacts about it (your models for instance),
you can also claim the paper as yours which will show up on your public profile at HF, add Github and project page URLs.

Would you like to host the model you've pre-trained on https://huggingface.co/models?
Hosting on Hugging Face will give you more visibility/enable better discoverability. We can add tags in the model cards so that people find the models easier, link it to the paper page, etc.

If you're down, leaving a guide [here](https://huggingface.co/docs/hub/models-uploading). If it's a custom PyTorch model, you can use the [PyTorchModelHubMixin](https://huggingface.co/docs/huggingface_hub/package_reference/mixins#huggingface_hub.PyTorchModelHubMixin)
class which adds `from_pretrained` and `push_to_hub` to the model which lets you to upload the model and people to download and use models right away.
If you do not want this and directly want to upload model through UI or however you want, people can also use [hf_hub_download](https://huggingface.co/docs/huggingface_hub/en/guides/download#download-a-single-file).

After uploaded, we can also link the models to the paper page (read [here](https://huggingface.co/docs/hub/en/model-cards#linking-a-paper)) so people can discover your model.

You can also build a demo for your model on [Spaces](https://huggingface.co/spaces), we can provide you a ZeroGPU [grant](https://huggingface.co/docs/hub/en/spaces-gpus#community-gpu-grants), which gives you A100 GPUs for free.

Let me know if you're interested/need any guidance :)

Kind regards,

Niels

### comment · OWNER · 2025-05-17

Thanks. We will release the demo and pre-trained model of AdaptCLIP on Huggingface.

### comment · NONE · 2025-05-19

Great, let me know if you need any help.

## #3 when the code will be released?
issue · closed (completed) · opened 2025-05-19 by NONE · closed 2025-09-26

Thanks for the great and amazing job!! Can't wait to check out the source code and give it a try—thank you so much!

### comment · OWNER · 2025-05-19

hi, @LFDarwin 

Thanks very much for your attention.

It may take some time for the code to be released, but we will release pre-trained models and online demos as soon as possible.

### comment · OWNER · 2025-12-15

@LFDarwin pre-trained model, training and testing code have been released.

## #4 when the code will be released?
issue · closed (completed) · opened 2025-07-29 by NONE · closed 2025-09-26

Thanks for the great and amazing job!! Can't wait to check out the source code and give it a try—thank you so much!

### comment · NONE · 2025-07-31

paper is cheap show me the code

### comment · OWNER · 2025-07-31

> paper is cheap show me the code

Please see our related works, AnoGen, OneNIP, and MetaUAS, they are all open source.

### comment · OWNER · 2025-08-13

> paper is cheap show me the code

@THUdsg Thanks for your attention. We will release the source code after the paper is accepted.

### comment · OWNER · 2025-12-15

@THUdsg @praycxy 
pre-trained AdaptCLIP model, training and testing code have been released.

## #5 不哈哈了
issue · closed (completed) · opened 2025-08-12 by NONE · closed 2025-08-12

(no text)

### comment · OWNER · 2025-08-12

@THUdsg 
1. 大部份提交到顶会的文章都不会提前 realse code, 难道你就因此判断人家是吹吗？
2. 论文还没有正式发表，喜欢则看看，不喜欢可以跳过，作者没有义务给你code;
3. 现在抄袭党防不胜防，论文 arxiv 已经公开, 然后 code 再公开，不是给这些人创造机会吗？

## #6 什么时候能开源训练代码供大家学习呢？
issue · closed (completed) · opened 2025-12-12 by NONE · closed 2025-12-16

(no text)

### comment · OWNER · 2025-12-12

正在整理，基本完成。等评测没有问题就开放。

<img width="790" height="435" alt="Image" src="https://github.com/user-attachments/assets/97dd3e2a-f47a-4a06-98ac-ea158569c4e6" />

非常感谢您的关注。

### comment · NONE · 2025-12-14

期待尽快看到您的大作

### comment · OWNER · 2025-12-15

@JinNiulrk pre-trained model, training and testing code have been released.

### comment · NONE · 2025-12-15

太赞了

### comment · NONE · 2025-12-16

> [@JinNiulrk](https://github.com/JinNiulrk) pre-trained model, training and testing code have been released.

很棒的工作

## #7 full shot的问题
issue · closed (completed) · opened 2025-12-17 by NONE · closed 2026-01-14

作者你好，您的工作非常棒！但我有几个问题想要请教，1、有些数据集的few-shot表现情况还不如0-shot，是不是意味着增加数据并不一定会提高性能；2、您使用过full-shot进行测试过吗？正常数据的模式可能会很多，并且在实际中需要不断增加good数据来降低误检率，这种算法能够实现这种交互吗？

### comment · OWNER · 2025-12-17

感谢您的关注。

1. few-shot 不如0-shot 的情况非常少，主要在医学场景 (其实本身不具备 few-shot 条件)。主要是医学影像场景的benchmark，要么没有正常的样本数据，要么正常的模式变化多样。个人觉得合理的医学影像场景的few-shot 模式应该是提供少量的异常，不是正常。 正常变化多样的few-shot 模式，对算法有更高的要求；

3. full-shot 意味着正常样本数据较为充分，特别正常模式多样的情况下，无监督AD 算法（使用正常样本训练）更适合。zero-shot 和 few-shot 模式更适合冷启动，不训练的场景；

## #8 你好，似乎adaptclip中的一些代码存在缺失，例如：model_load.py文件中的load_checkpoint函数中convert_to_custom_text_state_dict和convert_to_custom_text_state_dict没有提供
issue · closed (completed) · opened 2025-12-17 by NONE · closed 2025-12-18

你好，似乎adaptclip中的一些代码存在缺失，例如：model_load.py文件中的load_checkpoint函数中convert_to_custom_text_state_dict和convert_to_custom_text_state_dict没有提供

### comment · NONE · 2025-12-17

同时，adaptclip类中ModifiedResNet函数也没有提供

### comment · OWNER · 2025-12-17

谢谢您发现并提供以上问题，但目前代码完全可以训练和评测，无需担心。

针对您发现的问题，回复如下：
1. model_load.py 中的 ‘load_checkpoint‘  是冗余的，当前训练和评测以及模型载入没有使用；
2. ModifiedResNet 函数已在 clip.py 中提供 （[line 107](https://github.com/gaobb/AdaptCLIP/blob/be6390ac0620263a577b47d17887b4820273f67b/adaptcliplib/clip.py#L107)）;

### comment · NONE · 2025-12-17

感谢你的回复，我已经看到相关代码。

## #9 no requirement.txt?
issue · closed (completed) · opened 2025-12-17 by NONE · closed 2025-12-19

hello,why doesn't your code have requirement.txt?

### comment · OWNER · 2025-12-17

@Qquano 
Thank you！I have added the [requirement.txt](https://github.com/gaobb/AdaptCLIP/blob/main/requirements.txt).

### comment · NONE · 2025-12-18

hi,your requirements.txt  maybe have some problems...such as matplotlib==3.10.8 and gradio==6.1.0 and model==0.6.0...pypl maybe dont have these version packet...

### comment · OWNER · 2025-12-18

@Qquano The current [requirements.txt](https://github.com/gaobb/AdaptCLIP/blob/main/requirements.txt) is automatically generated by 'pipreqs' in the conda environment that I can run.

> hi,your requirements.txt maybe have some problems...such as matplotlib==3.10.8 and gradio==6.1.0 and model==0.6.0...pypl maybe dont have these version packet...

### comment · OWNER · 2025-12-18

Hi, @Qquano 

The [requirements.txt](https://github.com/gaobb/AdaptCLIP/blob/main/requirements.txt) have been fixed using [pigar](https://github.com/damnever/pigar).

> [@Qquano](https://github.com/Qquano) The current [requirements.txt](https://github.com/gaobb/AdaptCLIP/blob/main/requirements.txt) is automatically generated by 'pipreqs' in the conda environment that I can run.
> 
> > hi,your requirements.txt maybe have some problems...such as matplotlib==3.10.8 and gradio==6.1.0 and model==0.6.0...pypl maybe dont have these version packet...

## #10 Inquiry regarding the Dinomaly benchmark results on Real-IAD
issue · closed (completed) · opened 2025-12-23 by NONE · closed 2025-12-24

Hi,

I noticed that in your Real-IAD evaluation, the I-AUROC for Dinomaly is listed as 81.4, which seems to differ from the original Dinomaly paper's reported metrics.

Could you please clarify if this result was produced by your own internal testing? I'm curious about the evaluation setup or any specific configurations used.

Thanks!

### comment · OWNER · 2025-12-23

Thank you.

Please note that 81.4% I-AUROC for Dinomaly is derived from the latest [Real-IAD-Variety](https://arxiv.org/abs/2511.00540), not [Real-IAD](https://arxiv.org/abs/2403.12580) (89.3% I-AUROC).

Real-IAD-Variety: 160 categories

Real-IAD: 30 categories

## #11 Dataloader object list
issue · closed (completed) · opened 2025-12-26 by NONE · closed 2025-12-27

Hi, impressed work and Thanks for sharing the code~

I have a question regarding the dataloader in the Dataset class, it seems the objects list is from test set by default, if I want to use the train mode, should I change it to training objects list? 

<img width="1228" height="747" alt="Image" src="https://github.com/user-attachments/assets/1fd78ced-9d9d-443e-9b0f-931211e2dc93" />

### comment · OWNER · 2025-12-26

hi, @jyzhang2333 

We follow previous zero/few-shot AD works (e.g., AnomalyCLIP) and train model using test data (including normal and anomaly images) from an auxiliary dataset (e.g., MVTec or VisA). You are free to configure your own auxiliary dataset as needed.

> Hi, impressed work and Thanks for sharing the code~
> 
> I have a question regarding the dataloader in the Dataset class, it seems the objects list is from test set by default, if I want to use the train mode, should I change it to training objects list?
> 
> <img alt="Image" width="1228" height="747" src="https://private-user-images.githubusercontent.com/220318800/530323249-1fd78ced-9d9d-443e-9b0f-931211e2dc93.png?jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbSIsImtleSI6ImtleTUiLCJleHAiOjE3NjY3NDQ4NTgsIm5iZiI6MTc2Njc0NDU1OCwicGF0aCI6Ii8yMjAzMTg4MDAvNTMwMzIzMjQ5LTFmZDc4Y2VkLTlkOWQtNDQzZS05YjBmLTkzMTIxMWUyZGM5My5wbmc_WC1BbXotQWxnb3JpdGhtPUFXUzQtSE1BQy1TSEEyNTYmWC1BbXotQ3JlZGVudGlhbD1BS0lBVkNPRFlMU0E1M1BRSzRaQSUyRjIwMjUxMjI2JTJGdXMtZWFzdC0xJTJGczMlMkZhd3M0X3JlcXVlc3QmWC1BbXotRGF0ZT0yMDI1MTIyNlQxMDIyMzhaJlgtQW16LUV4cGlyZXM9MzAwJlgtQW16LVNpZ25hdHVyZT01NWU3YzhlZmIxZTYxZTM1ZjhjODdhNjc0MjE1ZWZmZDQ3ZTM3NWYyZmFjOGRlNWU3NWI5ZjZmZTYwNzJlMjc5JlgtQW16LVNpZ25lZEhlYWRlcnM9aG9zdCJ9.hXdZaKTfecNwbySnkKmerjC8b4IVvuEBu2WLFGykXyg">

### comment · NONE · 2025-12-27

> hi, [@jyzhang2333](https://github.com/jyzhang2333)
> 
> We follow previous zero/few-shot AD works (e.g., AnomalyCLIP) and train model using test data (including normal and anomaly images) from an auxiliary dataset (e.g., MVTec or VisA). You are free to configure your own auxiliary dataset as needed.
> 
> > Hi, impressed work and Thanks for sharing the code~
> > I have a question regarding the dataloader in the Dataset class, it seems the objects list is from test set by default, if I want to use the train mode, should I change it to training objects list?
> > <img alt="Image" width="1228" height="747" src="https://private-user-images.githubusercontent.com/220318800/530323249-1fd78ced-9d9d-443e-9b0f-931211e2dc93.png?jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbSIsImtleSI6ImtleTUiLCJleHAiOjE3NjY3NDQ4NTgsIm5iZiI6MTc2Njc0NDU1OCwicGF0aCI6Ii8yMjAzMTg4MDAvNTMwMzIzMjQ5LTFmZDc4Y2VkLTlkOWQtNDQzZS05YjBmLTkzMTIxMWUyZGM5My5wbmc_WC1BbXotQWxnb3JpdGhtPUFXUzQtSE1BQy1TSEEyNTYmWC1BbXotQ3JlZGVudGlhbD1BS0lBVkNPRFlMU0E1M1BRSzRaQSUyRjIwMjUxMjI2JTJGdXMtZWFzdC0xJTJGczMlMkZhd3M0X3JlcXVlc3QmWC1BbXotRGF0ZT0yMDI1MTIyNlQxMDIyMzhaJlgtQW16LUV4cGlyZXM9MzAwJlgtQW16LVNpZ25hdHVyZT01NWU3YzhlZmIxZTYxZTM1ZjhjODdhNjc0MjE1ZWZmZDQ3ZTM3NWYyZmFjOGRlNWU3NWI5ZjZmZTYwNzJlMjc5JlgtQW16LVNpZ25lZEhlYWRlcnM9aG9zdCJ9.hXdZaKTfecNwbySnkKmerjC8b4IVvuEBu2WLFGykXyg">

I see, Thanks!

## #12 您好！关于这篇文章检测结果的可视化代码
issue · closed (completed) · opened 2026-01-14 by NONE · closed 2026-06-01

非常棒的工作！关于这篇文章检测结果的可视化代码，是否也可以参考或直接使用:[AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP)
这个项目中的visualization.py来构建呢？

### comment · OWNER · 2026-01-15

可以参照 AnomalyCLIP 构建可视化

### comment · NONE · 2026-01-15

> 可以参照 AnomalyCLIP 构建可视化

好的，感谢！

### comment · NONE · 2026-01-15

您好！逻辑异常检测我们没有进行评测；你可以直接评测然后看看性能，如有遇到实际问题欢迎交流。

> 可以参照 AnomalyCLIP 构建可视化

您好，再打扰您一下，您有没有尝试将这个方法在mvtec-ad loco上进行测试呢？我想迁移过去看看在逻辑异常检测上效果如何

## #13 关于瑕疵检测的请教
issue · open · opened 2026-01-19 by NONE

尝试使用过PatchCore，AnomalyCLIP以及HETMM等方法，发现：
1. 瑕疵判断阈值难以确定，容易因为细微瑕疵导致误识别；
2. 对于工业上试用此类方法，因上述问题，难以保证稳定的识别效果；

请问作者，您对上述问题有什么看法和见解么，能够提供一些解决的建议么？

## #14 Few-Shot Prompt Data Anomaly Filtering in 'dataset/dataset.py'
issue · closed (completed) · opened 2026-01-20 by NONE · closed 2026-06-01

Hi,  

I'm reviewing 'dataset/dataset.py' for the few-shot setting and have a quick question.  
My understanding is that few-shot prompts should use normal (non-anomalous) images. However, at lines 227 and 240, data_tmp (used for prompts) seems to be assigned directly from meta_train_info[cls_name] without explicitly filtering for item['anomaly'] == 0.  

Shouldn't data_tmp be filtered to ensure only normal images are used, e.g., data_tmp = [item for item in data_tmp if item['anomaly'] == 0]?  

Am I misunderstanding the intended behavior here?  

Thanks for your great work!

### comment · OWNER · 2026-01-21

hi,

Thank you for pointing out this issue. Your understanding is correct. However, there is also no problem with our original code not filtering out anormaly images.

1. Generally, in standard anomaly detection datasets (e.g., MVTec and Visa), all training images are assumed to be normal. Therefore, the logic for filtering out anomaly images is not necessary;

2. In special cases, assuming the training dataset (such as Kvasir and Endo) does not contain normal images, we still default to randomly sampling few-shot anomaly images from the training set as visual prompts.

3. If the training dataset contains a mix of normal and anormaly images, filtering out anormaly images as you suggested would be more reasonable.

If you have any further questions, please feel free to discuss.

## #15 Alternating Learning
issue · closed (completed) · opened 2026-01-27 by NONE · closed 2026-01-29

请教大佬两个问题：
- 本文的Alternating Learning是严格意义上的吗？
- 我看代码所有的loss是一起放进优化器训练的，没有看见交替训练，是不是因为Visual Adapter 和 Textual Adapter 在数据流上是完全“断开”的？

### comment · OWNER · 2026-01-28

你的理解是对的。两个分支互不影响，所以确实可以同时学，但也确实是严格的交替学习（固定文本学习视觉，固定视觉学习文本）。可以理解为概念上是交替学习，实际执行是一起学习，这也是有趣的地方之一。

Accept-me ***@***.***>于2026年1月27日 周二21:06写道：

> *Accept-me* created an issue (gaobb/AdaptCLIP#15)
> <https://github.com/gaobb/AdaptCLIP/issues/15>
>
> 请教大佬两个问题：
>
>    - 本文的Alternating Learning是严格意义上的吗？
>    - 我看代码所有的loss是一起放进优化器训练的，没有看见交替训练，是不是因为Visual Adapter 和 Textual
>    Adapter 在数据流上是完全“断开”的？
>
> —
> Reply to this email directly, view it on GitHub
> <https://github.com/gaobb/AdaptCLIP/issues/15>, or unsubscribe
> <https://github.com/notifications/unsubscribe-auth/ACHR2B2WQ543LC3B7GRRA3T4I5PGNAVCNFSM6AAAAACTBFN7NGVHI2DSMVQWIX3LMV43ASLTON2WKOZTHA3DANJRGQ4TONA>
> .
> You are receiving this because you are subscribed to this thread.Message
> ID: ***@***.***>
>
-- 
---------------------------------------------------------------
Bin-Bin Gao, Ph.D，Senior Researcher
YouTu Lab, Tencent
Shenzhen 518075, China
Homepage: https://csgaobb.github.io/
Email: ***@***.***

### comment · NONE · 2026-01-29

谢谢您的解答

## #16 您好！关于shot设置。
issue · closed (completed) · opened 2026-01-30 by NONE · closed 2026-06-01

我发现代码中，在训练部分，sh脚本没有关于shot的设置，需要到train.py文件中进行设置。然而，测试的脚本文件是区分了不同的shot，并且自动进行逐一测试。那么我在默认1-shot的情况下完成训练，然后使用权重文件进行多种shot的测试，是否会与我在不同shot下完成训练并测试的结果不一样呢？

### comment · OWNER · 2026-02-01

@leejq666 

您好！两种不同的训练模式，导致的评测结果可能会存在偏差。但直觉上猜测影响不会太大。另外我想多讲几点如下：

首先，AdaptCLIP 为了简化模型训练流程，在模型设计上就天然支持zero-shot 模式和one-shot 一次训练，因为两种模式之间互不影响的架构设计；

其次，few-shot 模式只训 1-shot，但支持 >=1-shot 测试。特征对齐模块的最大作用是保证在1-shot 训练也能自然泛化到>=1-shot 测试。我们认为针对不同的 shot 进行模型训练是没有必要且冗余的（例如 早期的InCtrL）;

祝好！
欢迎进一步交流如还有问题。

### comment · NONE · 2026-02-02

> [@leejq666](https://github.com/leejq666)
> 
> 您好！两种不同的训练模式，导致的评测结果可能会存在偏差。但直觉上猜测影响不会太大。另外我想多讲几点如下：
> 
> 首先，AdaptCLIP 为了简化模型训练流程，在模型设计上就天然支持zero-shot 模式和one-shot 一次训练，因为两种模式之间互不影响的架构设计；
> 
> 其次，few-shot 模式只训 1-shot，但支持 >=1-shot 测试。特征对齐模块的最大作用是保证在1-shot 训练也能自然泛化到>=1-shot 测试。我们认为针对不同的 shot 进行模型训练是没有必要且冗余的（例如 早期的InCtrL）;
> 
> 祝好！ 欢迎进一步交流如还有问题。

好的，非常感谢您的回复！祝您科研顺利！

## #17 zero-shot
issue · closed (completed) · opened 2026-02-03 by NONE · closed 2026-06-01

请问如果是在mvtec上训练然后在visa上测试来判断零样本泛化能力，那训练脚本train.py和测试脚本test.py的shot数是都设置成1还是分别设置成什么

### comment · OWNER · 2026-02-03

您好，

训练时：shot默认设置是1, 因为zero-shot 和 few-shot 分支是独立的，训练互不影响。

测试时：如果是zero-shot 评测则设置为0；如果是one-shot 评测则设置为1.

### comment · NONE · 2026-02-03

好的，感谢

## #18 requirements版本问题
issue · closed (completed) · opened 2026-02-03 by NONE · closed 2026-06-01

我在pip安装时发现这个问题，请问应该如何处理
The conflict is caused by:
    The user requested pillow==11.3.0
    gradio 4.33.0 depends on pillow<11.0 and >=8.0

### comment · OWNER · 2026-02-03

问一下 Gemini 😄😄

Joe-Zz421 ***@***.***>于2026年2月3日 周二18:29写道：

> *Joe-Zz421* created an issue (gaobb/AdaptCLIP#18)
> <https://github.com/gaobb/AdaptCLIP/issues/18>
>
> 我在pip安装时发现这个问题，请问应该如何处理
> The conflict is caused by:
> The user requested pillow==11.3.0
> gradio 4.33.0 depends on pillow<11.0 and >=8.0
>
> —
> Reply to this email directly, view it on GitHub
> <https://github.com/gaobb/AdaptCLIP/issues/18>, or unsubscribe
> <https://github.com/notifications/unsubscribe-auth/ACHR2B7KSHGKDCLDZVLQAAD4KB2AHAVCNFSM6AAAAACTZTFYBGVHI2DSMVQWIX3LMV43ASLTON2WKOZTHA4TANJRGI3TINY>
> .
> You are receiving this because you are subscribed to this thread.Message
> ID: ***@***.***>
>
-- 
---------------------------------------------------------------
Bin-Bin Gao, Ph.D，Senior Researcher
YouTu Lab, Tencent
Shenzhen 518075, China
Homepage: https://csgaobb.github.io/
Email: ***@***.***

## #19 ViT-B-16+240版本模型的问题
issue · closed (completed) · opened 2026-03-31 by NONE · closed 2026-06-01

请问您用这个ViT-B-16+240版本的模型做了除VisA和Mvtec以外数据集的测试吗，是否可以公布测试结果？然后这个版本的模型权重文件可以提供吗？

### comment · OWNER · 2026-03-31

感谢关注。ViT-B-16+240版本的模型目前没有对除VisA和Mvtec以外数据集测试。如有兴趣，可以按照代码说明，自己训练模型，进行评测。

## #20 Regarding Dataset Processing for Datasets Other Than MVTec AD and VisA
issue · open · opened 2026-05-19 by NONE

Hello!

I hope you are doing well.

I would like to ask whether it would be possible to provide processing scripts for datasets other than MVTec AD and VisA.
I noticed that AdaptCLIP requires a meta.json file for training on datasets, but currently only the scripts for MVTec AD and VisA are available.

I would greatly appreciate your help and support.
Thank you very much in advance!

### comment · OWNER · 2026-06-01

Thank you for reaching out and for your interest in AdaptCLIP.

The native AdaptCLIP implementation specifically provides processing scripts for MVTec AD and VisA because it strictly follows the widely adopted Zero-Shot AD protocols. In this setup, these two datasets serve as the standard auxiliary training set.

If you would like to train the model on other custom datasets, you can freely do so by creating your own meta.json file. You just need to mimic the data structure used for MVTec AD or VisA.

I hope this helps! Please let me know if you have any further questions.

Best Regards,
