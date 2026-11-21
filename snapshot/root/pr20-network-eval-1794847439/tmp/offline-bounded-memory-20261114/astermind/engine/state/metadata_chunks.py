"""Stream large metadata into bounded SQLite rows with the existing JSON types."""
import json
import zlib

def write(db,metadata):
    db.execute('CREATE TABLE metadata_parts (field TEXT, sequence INTEGER, value BLOB, PRIMARY KEY(field,sequence)) WITHOUT ROWID')
    header=dict(metadata)
    for field in ('link_frames','events'):
        value=header.pop(field)
        items=value.items() if isinstance(value,dict) else value
        from itertools import islice
        items=iter(items)
        seq=0
        while batch:=list(islice(items,64 if field=='link_frames' else 8192)):
            data=json.dumps(batch,allow_nan=False,separators=(',',':')).encode()
            db.execute('INSERT INTO metadata_parts VALUES (?,?,?)',(field,seq,zlib.compress(data,1)))
            seq+=1
    header['chunked_fields']=['link_frames','events']
    db.execute('INSERT INTO metadata VALUES (?)',(json.dumps(header,allow_nan=False),))

def read(db):
    meta=json.loads(db.execute('SELECT value FROM metadata').fetchone()[0])
    shared_strings={}
    def shared(value):
        return shared_strings.setdefault(value,value) if isinstance(value,str) else value
    for field in meta.pop('chunked_fields',[]):
        data={} if field=='link_frames' else []
        for row, in db.execute('SELECT value FROM metadata_parts WHERE field=? ORDER BY sequence',(field,)):
            part=json.loads(zlib.decompress(row))
            if isinstance(data,dict):
                for link,history in part:
                    for record in history:
                        for key,val in record.items():
                            if isinstance(val,str):record[key]=shared(val)
                    data[shared(link)]=history
            else:
                for record in part:
                    for key,val in record.items():
                        if isinstance(val,str):record[key]=shared(val)
                data.extend(part)
        meta[field]=data
    return meta
