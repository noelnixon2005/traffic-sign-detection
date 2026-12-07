"""Independent AI-assisted synthetic traffic-sign demo, not the group assignment."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ['prohibitory', 'mandatory', 'danger']
HOG = cv2.HOGDescriptor((48,48),(16,16),(8,8),(8,8),9)


def render(rng, category, shifted=False):
    # Original fictional graphic, not a photograph or official road sign.
    img = rng.integers(55, 151, (240,320,3), dtype=np.uint8)
    img = cv2.GaussianBlur(img,(15,15),0)
    x,y = int(rng.integers(50,270)),int(rng.integers(50,190))
    r = int(rng.integers(12,33) if shifted else rng.integers(23,40))
    red, blue, white = (25,25,235), (230,80,20), (235,235,235)
    if category == 2:
        pts=np.array([[x,y-r],[x-r,y+r],[x+r,y+r]],np.int32)
        cv2.fillConvexPoly(img,pts,red)
        cv2.fillConvexPoly(img,np.array([[x,y-int(r*.57)],[x-int(r*.65),y+int(r*.72)],[x+int(r*.65),y+int(r*.72)]],np.int32),white)
        cv2.line(img,(x,y-int(r*.15)),(x,y+int(r*.35)),(30,30,30),max(2,r//8))
    else:
        cv2.circle(img,(x,y),r,red if category==0 else blue,-1)
        if category==0:
            cv2.circle(img,(x,y),int(r*.68),white,-1)
            cv2.line(img,(x-r//3,y),(x+r//3,y),(30,30,30),max(2,r//5))
        else:
            cv2.arrowedLine(img,(x,y+r//2),(x,y-r//2),white,max(2,r//6),tipLength=.45)
    if shifted:
        # Distractors and degraded imaging create a controlled domain shift.
        for _ in range(3):
            a,b=int(rng.integers(0,320)),int(rng.integers(0,240))
            cv2.rectangle(img,(a,b),(a+int(rng.integers(5,30)),b+int(rng.integers(5,25))),red if rng.random()<.5 else blue,-1)
        img=cv2.GaussianBlur(img,(7,7),0)
        img=np.clip(img.astype(float)*rng.uniform(.48,.85)+rng.normal(0,6,img.shape),0,255).astype(np.uint8)
    return img,(x-r,y-r,x+r+1,y+r+1)


def feature(img,box):
    x1,y1,x2,y2=box
    crop=cv2.resize(img[y1:y2,x1:x2],(48,48))
    return HOG.compute(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)).ravel()


def candidates(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    masks=[cv2.inRange(hsv,(0,85,55),(12,255,255)),cv2.inRange(hsv,(168,85,55),(179,255,255)),cv2.inRange(hsv,(95,85,55),(135,255,255))]
    mask=cv2.bitwise_or(cv2.bitwise_or(masks[0],masks[1]),masks[2])
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if w>=12 and h>=12 and .65<=w/h<=1.5 and cv2.contourArea(c)>=90:
            result.append((x,y,x+w,y+h))
    return sorted(result)


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0.0


def train(seed=42):
    rng=np.random.default_rng(seed); x=[]; y=[]
    for k in range(360):
        cat=k%3; img,box=render(rng,cat)
        x.append(feature(img,box)); y.append(cat)
    return make_pipeline(StandardScaler(),LinearSVC(random_state=seed,dual='auto',max_iter=5000)).fit(x,y)


def evaluate(model, output, shifted=False, seed=73, n=120):
    rng=np.random.default_rng(seed); tp=fp=fn=correct=0
    examples=[]
    for k in range(n):
        cat=k%3; img,gt=render(rng,cat,shifted); boxes=candidates(img)
        match=max(range(len(boxes)),key=lambda i:iou(boxes[i],gt),default=None)
        hit=match is not None and iou(boxes[match],gt)>=.5
        tp+=int(hit); fp+=len(boxes)-int(hit); fn+=int(not hit)
        pred=[int(model.predict([feature(img,b)])[0]) for b in boxes]
        correct+=int(hit and pred[match]==cat)
        if k<6:
            x1,y1,x2,y2=gt; cv2.rectangle(img,(x1,y1),(x2-1,y2-1),(0,230,0),1)
            for b,p in zip(boxes,pred):
                x1,y1,x2,y2=b; cv2.rectangle(img,(x1,y1),(x2-1,y2-1),(0,165,255),2)
                cv2.putText(img,NAMES[p],(x1,max(12,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.38,(0,165,255),1,cv2.LINE_AA)
            examples.append(img)
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
    output.mkdir(parents=True,exist_ok=True)
    if examples and len(examples)%3==0:
        gallery=np.vstack([np.hstack(examples[i:i+3]) for i in range(0,len(examples),3)])
        cv2.imwrite(str(output/('shifted.png' if shifted else 'clean.png')),gallery)
    return dict(images=n,tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.,conditional_category_accuracy=correct/tp if tp else None)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,default=Path('results')); args=p.parse_args()
    model=train(); results={'dataset':'synthetic graphics only','train_images':360,'clean':evaluate(model,args.output),'shifted':evaluate(model,args.output,True,seed=74)}
    (args.output/'metrics.json').write_text(json.dumps(results,indent=2)+'\n'); print(json.dumps(results,indent=2))

if __name__=='__main__': main()
