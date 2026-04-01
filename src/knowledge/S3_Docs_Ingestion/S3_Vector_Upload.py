import boto3

class S3_Vector_Connector:
    def __init__(self):
        self.s3vectors = boto3.client('s3vectors',region_name='us-east-1')
        self.s3_bucket = "climate-feat-vector"

    def upload_chunks(self, vectors):

        # self.s3vectors.create_index(
        #     vectorBucketName="climate-feat-vector",
        #     indexName="climate-feat-vec-index",
        #     dataType="float32",
        #     dimension=768,
        #     distanceMetric="cosine"
        # )
        BATCH_SIZE = 500

        for i in range(0, len(vectors), BATCH_SIZE):
            batch = vectors[i:i + BATCH_SIZE]
            self.s3vectors.put_vectors(
                vectorBucketName=self.s3_bucket,
                indexName="climate-feat-vec-index",
                vectors=batch
            )
    def verify_chunks(self):
        vector = self.s3vectors.get_vectors(
            vectorBucketName="climate-feat-vector",
            indexName="climate-feat-vec-index",
            keys=["ai-environmental-public-health-costs_#/texts/6::chunk_idx_0",
                  "2024-20-year-transmission-outlook-jul-31-2024_#/texts/15::chunk_idx_0",
                  "Data_Center_Consumption_FAQ_#/texts/7::chunk_idx_0",
                  "gross-and-net-load-peaks-fact-sheet_#/texts/1::chunk_idx_0"],
            returnData = True,
            returnMetadata = True
        )

        print(vector)