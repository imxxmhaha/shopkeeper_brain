# file_uploader.py MinIO Python SDK example
from minio import Minio
from minio.error import S3Error
import time

def main():
    client = Minio("192.168.10.111:9000",
                   access_key="minioadmin",
                   secret_key="minioadmin",
                   secure=False,
                   )

    source_file = r"D:\1.png"

    bucket_name = "test"
    destination_file = "tmp_1.png"

    # Make the bucket if it doesn't exist.
    found = client.bucket_exists(bucket_name)
    if not found:
        client.make_bucket(bucket_name)
        print("Created bucket", bucket_name)
    else:
        print("Bucket", bucket_name, "already exists")

    # Upload the file, renaming it in the process
    client.fput_object(
        bucket_name, destination_file, source_file,
    )
    print(
        source_file, "successfully uploaded as object",
        destination_file, "to bucket", bucket_name,
    )


if __name__ == "__main__":
    try:
        main()
    except S3Error as exc:
        print("error occurred.", exc)
