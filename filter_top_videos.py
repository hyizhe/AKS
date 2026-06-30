import torch
from PIL import Image
import requests
from transformers import CLIPProcessor, CLIPModel
import heapq
import numpy as np
import json
import argparse

# 只在需要时导入 LAVIS
try:
    from lavis.models import load_model_and_preprocess
    LAVIS_AVAILABLE = True
except ImportError:
    LAVIS_AVAILABLE = False

def download_image(url):
    """从 URL 下载图片"""
    url = url.strip()  # 清理 URL 首尾的空格和反引号
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return Image.open(requests.get(url, stream=True, timeout=30).raw)
    except Exception as e:
        print(f"下载图片失败: {url}, 错误: {e}")
        return None

def normalize_scores(scores):
    """归一化得分到 [0, 1] 范围"""
    scores_array = np.array(scores)
    if np.max(scores_array) == np.min(scores_array):
        # 所有得分都相同
        return np.ones_like(scores_array).tolist()
    normalized = (scores_array - np.min(scores_array)) / (np.max(scores_array) - np.min(scores_array))
    return normalized.tolist()

def calculate_scores(frames, query, model_type='clip', device='cpu'):
    """计算每个图片与查询的相关性得分"""
    scores = []
    
    if model_type == 'blip':
        if not LAVIS_AVAILABLE:
            raise ImportError("BLIP 模型需要 LAVIS 库，请先安装: pip install salesforce-lavis")
        
        model, vis_processors, text_processors = load_model_and_preprocess(
            "blip_image_text_matching", "large", device=device, is_eval=True
        )
        txt = text_processors["eval"](query)
        
        for i, url in enumerate(frames):
            print(f"正在处理第 {i+1}/{len(frames)} 张图片...")
            img = download_image(url)
            if img is None:
                scores.append(0.0)
                continue
            
            img_tensor = vis_processors["eval"](img).unsqueeze(0).to(device)
            with torch.no_grad():
                blip_output = model({"image": img_tensor, "text_input": txt}, match_head="itm")
            blip_scores = torch.nn.functional.softmax(blip_output, dim=1)
            scores.append(blip_scores[:, 1].item())
    
    elif model_type == 'clip':
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        model.to(device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        inputs_text = processor(text=query, return_tensors="pt", padding=True, truncation=True).to(device)
        text_features = model.get_text_features(**inputs_text)
        
        for i, url in enumerate(frames):
            print(f"正在处理第 {i+1}/{len(frames)} 张图片...")
            img = download_image(url)
            if img is None:
                scores.append(0.0)
                continue
            print('下载完成')
            inputs_image = processor(images=img, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                image_features = model.get_image_features(**inputs_image)
            clip_score = torch.nn.CosineSimilarity(dim=-1)(text_features, image_features)
            scores.append(clip_score.item())
    
    return scores

def meanstd(len_scores, dic_scores, n, fns, t1, t2, all_depth):
    """AKS 自适应分割算法"""
    split_scores = []
    split_fn = []
    no_split_scores = []
    no_split_fn = []
    
    for dic_score, fn in zip(dic_scores, fns):
        score = dic_score['score']
        depth = dic_score['depth']
        mean = np.mean(score)
        std = np.std(score)
        
        top_n = heapq.nlargest(n, range(len(score)), score.__getitem__)
        top_score = [score[t] for t in top_n]
        mean_diff = np.mean(top_score) - mean
        
        if mean_diff > t1 and std > t2:
            no_split_scores.append(dic_score)
            no_split_fn.append(fn)
        elif depth < all_depth:
            score1 = score[:len(score)//2]
            score2 = score[len(score)//2:]
            fn1 = fn[:len(score)//2]
            fn2 = fn[len(score)//2:]
            split_scores.append(dict(score=score1, depth=depth+1))
            split_scores.append(dict(score=score2, depth=depth+1))
            split_fn.append(fn1)
            split_fn.append(fn2)
        else:
            no_split_scores.append(dic_score)
            no_split_fn.append(fn)
    
    if len(split_scores) > 0:
        all_split_score, all_split_fn = meanstd(len_scores, split_scores, n, split_fn, t1, t2, all_depth)
    else:
        all_split_score = []
        all_split_fn = []
    
    all_split_score = no_split_scores + all_split_score
    all_split_fn = no_split_fn + all_split_fn
    
    return all_split_score, all_split_fn

def select_keyframes(scores, frames, max_num_frames=64, t1=0.8, t2=-100, all_depth=5, method='aks'):
    """选择关键帧（假设 scores 已经归一化）
    method: 'aks' (自适应) 或 'sort' (直接按得分排序)
    """
    num = max_num_frames
    
    if len(scores) <= num:
        # 如果图片数量小于等于要选择的数量，直接返回所有
        return frames
    
    if method == 'sort':
        # 直接按得分排序选择
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_indices = sorted_indices[:num]
        top_indices.sort()  # 保持原始顺序
        return [frames[i] for i in top_indices]
    else:
        # AKS 自适应方法（scores 已经归一化）
        a, b = meanstd(len(scores), [dict(score=np.array(scores), depth=0)], num, [frames], t1, t2, all_depth)
        
        out = []
        for s, f in zip(a, b):
            f_num = max(1, int(num / 2**(s['depth'])))  # 确保每个片段至少选 1 个
            f_num = min(f_num, len(s['score']))  # 不超过片段内的数量
            topk = heapq.nlargest(f_num, range(len(s['score'])), s['score'].__getitem__)
            f_nums = [f[t] for t in topk]
            out.extend(f_nums)
        
        # 去重并保持原始顺序
        seen = set()
        unique_out = []
        for item in out:
            if item not in seen:
                seen.add(item)
                unique_out.append(item)
                if len(unique_out) >= num:
                    break
        
        unique_out.sort(key=lambda x: frames.index(x))  # 保持原始顺序
        return unique_out

def main():
    parser = argparse.ArgumentParser(description='使用 AKS 选择关键帧')
    parser.add_argument('--model', type=str, default='blip', help='blip 或 clip')
    parser.add_argument('--max_frames', type=int, default=10, help='选择的最大关键帧数')
    parser.add_argument('--device', type=str, default='cpu', help='cuda 或 cpu')
    parser.add_argument('--method', type=str, default='aks', help='aks (自适应) 或 sort (按得分排序)')
    args = parser.parse_args()
    
    # 您的数据 - 17帧新图片
    frames_data = {
        'image_paths': [
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGu3CB02CBATBAAAAAAAAgSHICATxdv9DAQo9wtXBrY77uqY8HeCAAAAAAAOZVVZllV2cETCFUVU50NCFFAIiDsitv7qiRNAAAAAAAAAAAAAAAAAAAAAkBAAAAAAAAAXaABAMF392fcAAAAAAAAAoqCKAgp4u3eDA42c95c440861b21ae328908fd0ece9b174790061dbfd9373d62671aea8d8e940~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=56fc1cc2&x-expires=1781762400&x-signature=7zHaVdsWje3UihJZwBzEtK3rDfs%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuC9F17254hAAAAAAAAAQmGQAATxdv9DAQp9QHSRrY77uqYcYWBAAAAAAAQhENPVVTXhUQQhkQCZzQQFUUAUMI0K2edXVMoAAAAAAAAAAAAAAAAAAAAAgJAAAAAAAAAgiHEBgp4u3eHCAAAAAAAAAZaABAMF392PA6268e15d51e9cf3e9381f848df05d3a07b20d6a4680302d6652b600f38efa119~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=4f4f4179&x-expires=1781762400&x-signature=hS84xALJU2X9tjFSgdsSxNOqf%2Fk%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuE87DB5FCTAAAAAAAAAQAGIAATxdv9DAQp9Q4wFrY77uqYs4XBAAAAAAAOhVSOZDVYRFTKlVVKBFTTJUUAcuPxK2edXVM8CAAAAAAAAAAAAAAAAAAAAAZAAAAAAAAAYSCEAgp4u3ePBAAAAAAAAABYgAAMF392PAd5ec671807777241d9f6758adcbe5ed5624048a87ba73a3e28694d31a096556c~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=829cb844&x-expires=1781762400&x-signature=8GmNPElATJcUe7owvNF7hth1Y%2Fc%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGu618709F2YAAAAAAAAAwBHQAATxdv9DAQp9gBtoqY77uqYsCbBAAAAAAADdURQdlWCd0VN9UQGVzSTFUUAQfEUVs9dXVM2CAAAAAAAAAAAAAAAAAAAAAUAAAAAAAAAIMBIAgp4u3ejBAAAAAAAAAHcABAMF392PAb8e8d265b6f9f622e0e0e7444f6e6a2c8b53a27938109385a4d9da5c00c764c2~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=619b895f&x-expires=1781762400&x-signature=fM4NjYoyngOm5MQ72%2Bk9ibfI1nU%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGu6894E12AjAAAAAAAAAwEGIAATxdv9DAQp9QwTyqY77uqYsJZBAAAAAAAHRFSRZzRMBFSIxEVIhlQ2IUUAc86rK2edXVMKBAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAYAEIAgp4u3ePCAAAAAAAAATYgAAMF392PA3eab672ab4e1dd83812b65f0dc246b009f0d382cb8cde83dc869300c8dae0065~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=46320a70&x-expires=1781762400&x-signature=XXzGMiOgS%2FaCNgUOqrnHXMzlxRU%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuB3FD31FCUAAAAAAAAAwcDUAATxdv9DAQp9g6zwqY77uqYsDPBAAAAAAAHZ0NLZjQyUlWRNFUEtEWFJUUAE5fXUs9dXVM0CAAAAAAAAAAAAAAAAAAAAgLAAAAAAAAAYSCEAgp4u3eTBAAAAAAAAAzNQBAMF392PAb301c6635a11c53192ebf33c2a1bee8ca5be7a362f685195de1bde8dc18de51d~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=caa4f9af&x-expires=1781762400&x-signature=54zYIAySvt2lpdE6n0vYKiU68rc%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuDB6DA01FyAAAAAAAAAASKwCATxdv9DAQp9AQT1WZ77uqY02VBAAAAAAAYh1VOVTRKBFSHV0QIFkVNJUUAYcKtV2edXVMuDAAAAAAAAAAAAAAAAAAAAgJAAAAAAAAAISCEAgp4u3eXBAAAAAAAAAFcgAAMF392PAf80494dac3a4e8f9a45e8978664a310c28a3c430d5b74f971e008067fb9c78dc~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=62340313&x-expires=1781762400&x-signature=RsBiYUEUbqJYjUe6%2BFwow%2FgqoCc%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuB7826649pAAAAAAAAAQBFIAATxdv9DAQp9QABfvy23dVx463CAAAAAAAaBlTKdkWSd1VStETLNzV1IUUAMKmfrs9dXVMMDAAAAAAAAAAAAAAAAAAAAgZAAAAAAAAAYsDIAgp4u3enCAAAAAAAAAFUgAAMF392PA9967c4f9a0ba5a164dc874efe6a66a5529a18a4bcae8bc6c4aabbd88a76686ca~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=7b4b5e8a&x-expires=1781762400&x-signature=sTt7NbDNkXwcCNLoDOeAMLeJPxs%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGu357C4617wAAAAAAAAAQdEIAATxdv9DAQp9QOEZYZ77uqY85WBAAAAAAAUtkM1clWZVVTBdENHpFTJJUUAY3EGW2edXVMuCAAAAAAAAAAAAAAAAAAAAATAAAAAAAAAYgDEAgp4u3eDDAAAAAAAAA1RgAAMF392PAc896a099c9fd5a94af43d083341c44a997e180f7220381851372ed771c3c2aec~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=cd0afa27&x-expires=1781762400&x-signature=GuzirFtVDxeW%2BnF3aSaeyCnxWYI%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuE42FC1B2UAAAAAAAAAQBCMAATxdv9DAQp9w4JCbZ77uqYMmQBAAAAAAABxUUZV0NCh1UaNURJVEUOFUUAw4TwW2edXVM2DAAAAAAAAAAAAAAAAAAAAgTAAAAAAAAA4mCKAgp4u3eTBAAAAAAAAAFIwAAMF392PAbad6b745631fc37bf4d766fb6febdb954b8930fb53e2a3a37c72c254b90ac9b6~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=1e45dad4&x-expires=1781762400&x-signature=TTRnoHkVEc%2Bo0JeQqNAFqx4hIJk%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGu62095AC0ZBAAAAAAAAAEHwCATxdv9DAQp9APVf2y23dVxYTvCAAAAAAAKlVNT50VZNVNDlkNINkWTFUUAUss3W2edXVMIAAAAAAAAAAAAAAAAAAAAAgRAAAAAAAAAokDIAgp4u3ebCAAAAAAAAADMQAAMF392PAb538803993a17a98c924b811cb431b36278429f04c487520a987be4e3b573042~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=31441e64&x-expires=1781762400&x-signature=hQhDa%2BpxgR5By4ZRNMarJ5%2F4ceU%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuE782DA2EoAAAAAAAAAgRHICATxdv9DAQp9g2B8cZ77uqYcWXBAAAAAAAJVDVRd0N1o1UEVENOZFSUFUUAc9xOX2edXVMaBAAAAAAAAAAAAAAAAAAAAgLAAAAAAAAAYkDIAgp4u3eDDAAAAAAAAARcgAAMF392PAc39adce462580b256088f4a0ca94f3bd8af1a9cbdd564f2a87695e83a78eb48b~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=e28424a5&x-expires=1781762400&x-signature=wNo%2BUNhLbc%2BPWGiGj5p36MMhUPY%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuBF9B5A11TAAAAAAAAAQaCUAATxdv9DAQo9AlmGfy23dVxYQ7BAAAAAAAS1EVURFNW5USyUTN0I0MBFFA0OW8ltv7qixUAAAAAAAAAAAAAAAAAAAAAMCAAAAAAAAARYgAAMF392fJAAAAAAAAAINBKAgp4u3eDA0537b6ee72684311ec65efe4b3921e1d831d034cf3aed1d43c15f0947c6a99d6~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=6a8218e0&x-expires=1781762400&x-signature=SRCF1VXMqJ0kJRKFmOaQG5Pwc7w%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuFFF13AE8iAAAAAAAAAQOFUAATxdv9DAQp9AYXXLa77uqYchDBAAAAAAANF0RUNUW0MFUZhlNCdVWBFUUAk9k1i2edXVMUDAAAAAAAAAAAAAAAAAAAAgLAAAAAAAAAoGBKAgp4u3eLCAAAAAAAAA5UQBAMF392PA5c9ed637cbc11a9b8aeff08679f5c77f1be2cf5211f5b6d9aab52e35329ccfc2~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=9bff8c23&x-expires=1781762400&x-signature=RH43WE9obiMFz21yLJQKwYiZbUo%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuC5D2C160RBAAAAAAAAAHEgCATxdv9DAQp9whWcJa77uqYIRHBAAAAAAAaRTURVTQzEVNTd1RDdTVQJUUAA30Wi2edXVMeBAAAAAAAAAAAAAAAAAAAAATAAAAAAAAAQcHQAATxdv9HCAAAAAAAAADYgAAMF392PAce09c4626fd085f72344783bdc967db1e4fdfcf7cbad0f0260d49f7e348e22cf~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=efd7c1e1&x-expires=1781762400&x-signature=XL18b95WPRJcXUS8TAKraZdPWnc%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGuCB9C238FgAAAAAAAAAgPHICATxdv9DAQq9QefPtotv7qixYNEAAAAAAAC10ULtEWXFUNF9kVFlVRIFUUA8R40i2edXVMoBAAAAAAAAAAAAAAAAAAAAAbAAAAAAAAAIPBCAgp4u3efGAAAAAAAAASAgBAYKu7tfAA6092c200bd0cf9196d3a1e005f397c53ced798f1726ce73ea903a89f348a3cd1~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=536f4f91&x-expires=1781762400&x-signature=UKdgAW3s18OOAMQKFMRBcjw25KQ%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M=',
            'https://p16-vod-akita-tcs-sign-sg.ibyteimg.com/tos-alisg-imdg-0068-sg/BGu86F9B2C6yAAAAAAAAAwNFUAATxdv9DAQp9gjxPOa77uqYkaWBAAAAAAAJdVVLlFSUV1RIhlMGlFWVFUUA0Ztjj2edXVMAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAYOCIAgp4u3eLDAAAAAAAAA3UQBAMF392PA43740cf59d9d88636e31daccae3df909eafdf44b33102cdbf31e83c8c575830c~tplv-fbsuwqx9ww-image.jpg?dr=17202&refresh_token=508294e7&x-expires=1781762400&x-signature=35seGIXgUWtHm6wDSt4IS18LRtg%3D&t=c688e45d&ps=af72bce3&shp=03300366&shcp=8a5d8099&idc=my2&orc=dcc.mlexpress.data_preprocessor&rc=QGkzbzdtbzlydzk6MzM4NzM0QGEjMGUtMjJka3BtYS0tZDFgc3M='
        ]
    }
    
    query = '''Target brand: Beneful 

Find frames that are visually relevant to Beneful, including the Beneful brand name, logo, fashion products, bags, clothing, packaging, storefront, product placement, on-screen text, ads, or sentiment evidence toward Beneful in the video.'''
    
    print("="*60)
    print("AKS 关键帧选择示例")
    print("="*60)
    print(f"模型: {args.model}")
    print(f"设备: {args.device}")
    print(f"要选择的关键帧数: {args.max_frames}")
    print(f"选择方法: {args.method}")
    print(f"图片数量: {len(frames_data['image_paths'])}")
    print("="*60)
    
    # 1. 计算得分
    print("\n正在计算图片与查询的相关性得分...")
    scores = calculate_scores(frames_data['image_paths'], query, model_type=args.model, device="gpu" if torch.cuda.is_available() else "cpu")
    
    # 2. 立即归一化
    print("\n正在归一化得分...")
    normalized_scores = normalize_scores(scores)
    
    # 保存原始得分和归一化得分
    with open('./example_scores.json', 'w') as f:
        json.dump(scores, f, indent=2)
    with open('./example_normalized_scores.json', 'w') as f:
        json.dump(normalized_scores, f, indent=2)
    print(f"原始得分已保存到 example_scores.json")
    print(f"归一化得分已保存到 example_normalized_scores.json")
    
    # 3. 选择关键帧
    print(f"\n正在使用 {'AKS 自适应' if args.method == 'aks' else '直接排序'} 算法选择关键帧...")
    keyframes = select_keyframes(
        normalized_scores, 
        frames_data['image_paths'], 
        max_num_frames=args.max_frames,
        method=args.method
    )
    
    # 保存关键帧
    with open('./example_keyframes.json', 'w') as f:
        json.dump(keyframes, f, indent=2)
    
    print("\n" + "="*60)
    print(f"选择了 {len(keyframes)} 个关键帧:")
    print("="*60)
    for i, kf in enumerate(keyframes):
        print(f"{i+1}. {kf}")
    print("\n关键帧列表已保存到 example_keyframes.json")

if __name__ == "__main__":
    main()
