import pickle
class Archive:
 def __init__(self,path):self.path=path;self.fp=path.open('xb',buffering=262144);self.n=0
 def append(self,row):pickle.dump(row,self.fp,protocol=5);self.n+=1
 def __len__(self):return self.n
 def __iter__(self):
  self.fp.flush()
  with self.path.open('rb') as f:
   for _ in range(self.n):yield pickle.load(f)
def attach(cell,plane,path):
 assert len(plane.records)==0
 plane.records=Archive(path)
 def bind(name):
  old=getattr(cell,name)
  def wrapped(*a,**k):
   prev=getattr(plane,'counters_only',False);plane.counters_only=True
   try:return old(*a,**k)
   finally:plane.counters_only=prev
  setattr(cell,name,wrapped)
 bind('_apply_kv');bind('_record_load')
