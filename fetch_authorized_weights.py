# Author: Yi-Tien Li
# Revised: 2026-12-18
# https://hub.tmu.edu.tw/en/persons/yi-tien-li/
# Copyright (c) 2026. All rights reserved. See RIGHTS.md for applicable rights and terms.

"""Retrieve a checksum-verified checkpoint bundle from authorized HTTPS storage."""
import argparse
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from authorized_weights import extract

class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise ValueError("HTTPS redirect required")
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    url=os.environ.get("AUTHORIZED_WEIGHTS_URL",""); digest=os.environ.get("AUTHORIZED_WEIGHTS_SHA256","")
    if urllib.parse.urlparse(url).scheme!="https" or not re.fullmatch("[a-fA-F0-9]{64}",digest):
        p.error("Configure authorized HTTPS URL and SHA256 as environment secrets")
    os.umask(0o077)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"weights.zip"
            opener=urllib.request.build_opener(HTTPSOnly())
            with opener.open(url,timeout=120) as src, path.open("wb") as dst:shutil.copyfileobj(src,dst)
            cfg=extract(path,a.out,digest)
        print("Verified checkpoint bundle:",", ".join(cfg["models"]))
    except Exception:
        raise SystemExit("Authorized checkpoint retrieval or checksum verification failed")
if __name__=="__main__":main()
