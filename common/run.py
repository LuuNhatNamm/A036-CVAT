"""A-036 · check, test locally or explicitly prelabel one empty CVAT task."""
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
import argparse
import getpass
import hashlib
import ipaddress
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parent
PROFILE = json.loads((ROOT / 'machine.json').read_text('utf8'))
NAMES = tuple(row['name'] for row in json.loads((ROOT/'labels.json').read_text('utf8')))
from src.constants import CLASS_NAMES
if NAMES != CLASS_NAMES:
    raise ValueError('labels.json khác thứ tự 19 lớp của mô hình.')


def read_state(file):
    import torch
    if not file.is_file():
        raise FileNotFoundError(f'Đặt best.pt của {PROFILE["run"]} trong {ROOT} hoặc chỉ định --weights.')
    with file.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if PROFILE.get('sha256') and sha != PROFILE['sha256']:
            raise ValueError('Sai SHA-256. Nam cần best.pt Run 5, không dùng bản Run3/best.pt trong ZIP kết quả.')
        print('SHA-256', sha)
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=True)
    cfg = state['config']
    if cfg['run_name'] != PROFILE['run']:
        raise ValueError(f"Sai run: {cfg['run_name']} · cần {PROFILE['run']}")
    if 'optimizer' in state or not state.get('model'):
        raise ValueError('Cần best.pt với khóa model và config theo định dạng M33.')
    if PROFILE.get('step') and state['iter'] != PROFILE['step']:
        raise ValueError('Sai bước checkpoint Run 5.')
    mc = cfg['model']
    if mc['arch'] != PROFILE['arch'] or (PROFILE.get('hf_id') and PROFILE['hf_id'] != mc['hf_id']):
        raise ValueError('Sai kiến trúc model.')
    print('Checkpoint:', cfg['run_name'], '· bước', state.get('iter'))
    return state


def load_model(state, device, fast):
    import torch
    import numpy as np
    from torchvision.transforms.v2 import functional as TF
    from torchvision.transforms import InterpolationMode
    from src.models import SegFormer, SegMAN
    cfg = state['config']
    mc, hw, data = cfg['model'], cfg.get('hw', {}), cfg.get('data', {})
    is_nam = PROFILE['arch']=='segman'
    if is_nam and device != 'cuda':
        raise RuntimeError('SegMAN-S cần CUDA, NATTEN và Oflex. Kiểm tra môi trường Linux của Nam.')
    net = SegMAN(mc) if is_nam else SegFormer()
    net.load_state_dict(state.pop('model'), strict=True)
    net = net.to(device).eval()
    mean = mc.get('mean', data.get('mean', [0.485, 0.456, 0.406]))
    std = mc.get('std', data.get('std', [0.229, 0.224, 0.225]))
    short = int(hw.get('eval_short') or hw.get('base_short') or PROFILE['short'])
    prec = hw.get('precision', 'fp16')
    views = [(short, False)]
    if is_nam:
        recipe = json.loads((ROOT/'inference.json').read_text('utf8'))
        if (recipe['sha256'] != PROFILE['sha256'] or recipe['run_name'] != PROFILE['run']
            or recipe['factors'] or recipe['views'] != [[512,False],[512,True],[640,False],[640,True]]):
            raise ValueError('Cấu hình suy luận Run 5 bị thay đổi.')
        views = [(512, False)] if fast else recipe['views']
        prec = recipe['precision']
    if prec == 'bf16' and device=='cuda' and not torch.cuda.is_bf16_supported():
        prec = 'fp32'
    dtype = {'fp16':torch.float16,'bf16':torch.bfloat16}.get(prec)
    amp = device == 'cuda' and dtype is not None
    print('Thiết bị', device, '·', prec if amp else 'fp32', '· các lượt (cạnh ngắn, lật ngang)', views)

    @torch.inference_mode()
    def predict(image):
        rgb = np.asarray(image.convert('RGB')).copy()
        h,w = rgb.shape[:2]
        raw = torch.from_numpy(rgb).permute(2,0,1).contiguous()
        total = None
        # One view at a time, so Nam's 4 GB card does not hold four sets of logits.
        for edge, flip in views:
            size = [round(h*edge/min(h,w)), round(w*edge/min(h,w))]
            x = TF.resize(raw, size, interpolation=InterpolationMode.BILINEAR, antialias=True)
            x = TF.normalize(x.float().div_(255), mean, std).unsqueeze(0).to(device)
            with torch.autocast('cuda', dtype=dtype or torch.float16, enabled=amp):
                logits = net.predict_logits(x.flip(-1) if flip else x)
            out = torch.nn.functional.interpolate(logits.float(),size=(h,w),mode='bilinear',align_corners=False)
            if flip:
                out = out.flip(-1)
            if total is None:
                total = out
            else:
                total.add_(out)
            del x, logits, out
        total.div_(len(views))
        if total.shape != (1,19,h,w) or not torch.isfinite(total).all().item():
            raise ValueError('Đầu ra không hợp lệ.')
        return total.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
    return predict


def masks_for_cvat(mask):
    import numpy as np
    from cvat_sdk import auto_annotation as aa
    from cvat_sdk.masks import encode_mask
    if mask.ndim!=2 or mask.dtype!=np.uint8 or mask.size==0 or mask.max()>=len(NAMES):
        raise ValueError('Mask phải có ID từ 0 đến 18.')
    # One semantic mask per present class, including road (ID 0).
    result=[]
    for i in np.unique(mask):
        bitmap = mask == i
        yy,xx = np.nonzero(bitmap)
        box = [int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1]
        result.append(aa.mask(int(i),encode_mask(bitmap,box)))
    return result


def selftest():
    import numpy as np
    from cvat_sdk.masks import decode_mask
    a = (np.arange(19*11, dtype=np.uint8)%19).reshape(11,19)
    a[0,0] = 18
    b = np.full_like(a,255)
    shapes = masks_for_cvat(a)
    for shape in shapes:
        bitmap = decode_mask(shape.points,image_width=a.shape[1],image_height=a.shape[0])
        b[bitmap] = shape.label_id
    if not np.array_equal(a,b) or len(shapes)!=19:
        raise ValueError('Sai dữ liệu khi mã hóa mask.')
    print('OK · Kiểm tra mã hóa và giải mã 19 lớp trên dữ liệu giả. Chưa đo chất lượng model.')


def validate_task(task):
    labels = task.get_labels()
    if (len(labels)!=len(NAMES) or {lab.name for lab in labels}!=set(NAMES)
        or any(str(lab.type) not in ('mask','any') for lab in labels)):
        raise ValueError('Kiểm tra tên và kiểu của đủ 19 lớp theo labels.json.')
    if task.size is None or task.size < 1:
        raise ValueError('Task chưa có ảnh.')
    ann = task.get_annotations()
    if ann.shapes or ann.tags or ann.tracks:
        raise ValueError('Task đã có nhãn. Hãy chọn bản sao trống để tránh trộn kết quả.')


def submit(client, task_id, predict):
    from cvat_sdk import auto_annotation as aa
    task = client.tasks.retrieve(task_id)
    validate_task(task)
    print('Task',task.id,task.name, '·',task.size,'ảnh ·',PROFILE['title'])
    answer = input(f'Gõ {task.id} để tạo mask trên task trống này, Enter để hủy: ').strip()
    if answer != str(task.id):
        print('Đã hủy, chưa ghi annotation.')
        return
    class Detector:
        spec = aa.DetectionFunctionSpec(labels=[aa.label_spec(n,i,type='mask') for i,n in enumerate(NAMES)])
        done = 0
        def detect(self, context, image):
            self.done += 1
            print(f'Ảnh {self.done}/{task.size}',flush=True)
            result = masks_for_cvat(predict(image))
            if self.done == task.size:
                validate_task(task)
            return result
    validate_task(task)
    aa.annotate_task(client,task.id,Detector(),clear_existing=False,allow_unmatched_labels=False,conv_mask_to_poly=False)
    count=len(task.get_annotations().shapes)
    if count == 0:
        raise ValueError('Chưa xác nhận thấy mask trong task.')
    print(f'CVAT đã trả về {count} shape trong task {task.id}. Mở task để QC.')


def server_url(url):
    p = urlsplit(url)
    if not p.hostname or p.query or p.fragment or p.path not in ('','/') or p.username is not None:
        raise ValueError('Chỉ điền URL máy chủ CVAT, không kèm đường dẫn task hoặc thông tin đăng nhập.')
    local = p.hostname in ('localhost','127.0.0.1','::1')
    try:
        netbird = ipaddress.ip_address(p.hostname) in ipaddress.ip_network('100.64.0.0/10')
    except ValueError:
        netbird = False
    if p.scheme!='https' and not (p.scheme=='http' and (local or netbird)):
        raise ValueError('Dùng HTTPS hoặc địa chỉ IP nội bộ NetBird đã xác minh của máy Phú.')
    return url.rstrip('/')


def main():
    ap=argparse.ArgumentParser(description=PROFILE['title'])
    ap.add_argument('mode',choices=['check','test','task'],nargs='?',default='check')
    ap.add_argument('--weights',type=Path,default=ROOT/'best.pt')
    ap.add_argument('--image',type=Path)
    ap.add_argument('--server')
    ap.add_argument('--org')
    ap.add_argument('--task',type=int)
    ap.add_argument('--fast',action='store_true',help='Nam: một ảnh 512, không lật')
    ap.add_argument('--cpu',action='store_true',help='Chỉ dành cho SegFormer')
    args=ap.parse_args()
    print(PROFILE['title'], '·', PROFILE['owner'], '·', PROFILE['gpu'])
    if args.mode=='test' and not args.image:
        ap.error('Cần --image đường_dẫn_ảnh.jpg')
    if args.mode=='task' and not (args.server and args.task and args.task>0):
        ap.error('Cần --server URL_CVAT --task ID')
    if args.fast and PROFILE['arch']!='segman':
        ap.error('--fast chỉ dành cho Nam.')
    if args.mode=='task':
        host=server_url(args.server)
    selftest()
    import torch
    if torch.cuda.is_available():
        print('GPU thực tế:',torch.cuda.get_device_name(0), '·',round(torch.cuda.get_device_properties(0).total_memory/2**30,1),'GiB')
    else:
        print('Chưa thấy CUDA trong môi trường Python.')
    state=read_state(args.weights)
    if args.mode=='check':
        print('Đúng thông tin checkpoint. Tiếp theo chạy test với một ảnh.')
        return
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError('Cần PyTorch CUDA. Với SegFormer có thể thêm --cpu để thử.')
    device='cpu' if args.cpu else 'cuda'
    predict=load_model(state,device,args.fast)
    if args.mode=='test':
        from src.constants import PALETTE
        from PIL import Image
        with Image.open(args.image) as im:
            rgb=im.convert('RGB')
        mask=predict(rgb)
        shapes=masks_for_cvat(mask)
        dest=ROOT/'outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        dest.mkdir(parents=True)
        Image.fromarray(mask).save(dest/'train_id.png')
        label=Image.fromarray(mask)
        label.putpalette([x for c in PALETTE for x in c])
        Image.blend(rgb,label.convert('RGB'),0.45).save(dest/'preview.png')
        print(len(shapes),'lớp có mặt · kết quả cục bộ', dest)
        if device=='cuda':
            print('Đỉnh bộ nhớ tensor PyTorch:',round(torch.cuda.max_memory_allocated()/2**20),'MiB')
        return
    from cvat_sdk import make_client
    if not sys.stdin.isatty():
        raise RuntimeError('Chạy trong terminal tương tác.')
    print('Kiểm tra đúng máy chủ của Phú trước khi nhập token:',host)
    with warnings.catch_warnings():
        warnings.simplefilter('error',getpass.GetPassWarning)
        pat=getpass.getpass('CVAT Personal Access Token của riêng bạn (ẩn): ').strip()
    if not pat:
        raise ValueError('Chưa nhập CVAT token.')
    with make_client(host=host,access_token=pat) as client:
        if args.org: client.organization_slug=args.org
        submit(client,args.task,predict)


if __name__=='__main__':
    try:
        main()
    except ModuleNotFoundError as e:
        sys.exit(f'Thiếu thư viện {e.name}. Xem HUONG_DAN.txt và kiểm tra môi trường đang dùng.')
    except (ValueError,FileNotFoundError,KeyError,RuntimeError) as e:
        sys.exit(f'Dừng: {e}')

