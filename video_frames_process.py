import requests
from typing import List, Optional, Dict, Any
from pathlib import Path
from yarl import URL
from filter_top_videos import calculate_scores,select_keyframes,normalize_scores
BASE_URL: URL = URL("http://mlexpress.byteintl.net")
DEFAULT_TIMEOUT = 30


def _request(
    method: str,
    url: str,
    data: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, Any]] = None,
    return_type: str = "json",
    parse_func: Optional[callable] = None,
) -> Any:
    """
    Internal request function with retry mechanism.
    
    Args:
        method: HTTP method (get, post, etc.)
        url: Request URL
        data: Request body data
        headers: Request headers
        return_type: Expected return type ('json', 'text', or 'bytes')
        parse_func: Optional function to parse the response
        
    Returns:
        Response data in the specified format
    """
    response = requests.request(
        method=method,
        url=url,
        json=data,
        headers=headers,
        timeout=DEFAULT_TIMEOUT,
    )
    response.raise_for_status()
    
    if return_type == "json":
        result = response.json()
        if parse_func:
            return parse_func(result)
        else:
            return result
    elif return_type == "text":
        return response.text
    elif return_type == "bytes":
        return response.content
    else:
        return response

def get_video_detail(vid: str) -> Dict[str, Any]:
    """
    Retrieves video detail for a given video ID.
    
    Args:
        vid: The video ID to query.
        
    Returns:
        Video detail dictionary.
    """
    url = BASE_URL / "data_preprocessor" / "video_data_extraction"
    data = {"input": {"vid": vid}}
    return _request(method="post", url=str(url), data=data)


def get_frames(vid, start_time, duration, imagex: bool = True, target_frame_num: int = 10) -> List[str]:
    """
    Extracts video frames for a given video ID.
    
    Args:
        vid: The video ID to process.
        start_time: Start time in seconds.
        duration: Duration in seconds.
        imagex: Whether to use imagex URL type (default: False).
        frame_num: Number of frames to extract (default: 0, uses DEFAULT_FRAME_NUM).
        
    Returns:
        List of frame URLs, or empty list if extraction fails.
    """
    candidate_frame_num=min(target_frame_num*10,int(2*(duration+0.99999999)))
    print(f"需要从{start_time:.2f}开始到{start_time+duration:.2f}结束抽帧{candidate_frame_num}帧")
    url = BASE_URL / "data_preprocessor" / "frame_extraction"
    data = {
        "input": {"vid": vid},
        "config": {
            "mode": 0,
            "frame_viewer_parameter": {
                "url_type": [0, 2][imagex],
            },
            "ml_frames_parameter": {
                "opt": 1,
                "start_time": start_time,
                "duration": duration,
                "frame_num": candidate_frame_num ,
                "need_first_frame": False,
                "need_last_frame": False,
            },
        },
    }
    try:
        result = _request(method="post", url=str(url), data=data)
        return [frame["url"] for frame in result["frames"]]
    except Exception as e:
        print(f"发生错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return []


if __name__ == "__main__":
    video_id = "v1c044g50000d7p6stnog65l5j04hl30"
    video_detail=get_video_detail(video_id)
    target_frame_num=10
    frames = get_frames(video_id, 0, video_detail["duration"],target_frame_num=target_frame_num)

    frames_list=[]
    if frames:
        print(f"成功提取 {len(frames)} 帧:")
        for i, frame_url in enumerate(frames, 1):
            print(f"第 {i} 帧: {frame_url}")
            frames_list.append(frame_url)
    else:
        print("未能提取任何视频帧")
    query = '''Target brand: Beneful Find frames that are visually relevant to Beneful, including the Beneful brand name, logo, fashion products, bags, clothing, packaging, storefront, product placement, on-screen text, ads, or sentiment evidence toward Beneful in the video.'''
    scores = calculate_scores(frames_list, query, model_type="clip", device="cpu")
    normalized_scores = normalize_scores(scores)
    keyframes = select_keyframes(
        normalized_scores, 
        frames_list, 
        max_num_frames=target_frame_num,
        method="sort"
    )
    print(keyframes)

