// run_gemm <file.metal>: dispatches a logged qgemm_cmma_h (64x64 tile, ks 64) on rows 64, k 256, tokens 9, group 64
// with fixed random inputs; prints out[t][r] (t < 2, r < 6), a sign map and a checksum. n16 prints zeros, n32 does not.
// clang -fobjc-arc -framework Metal -framework Foundation run_gemm.m -o run_gemm
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(int argc, char **argv) { @autoreleasepool {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
  NSError *err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&err];
  if (!lib) { printf("%s\n", err.localizedDescription.UTF8String); return 1; }
  id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:lib.functionNames[0]] error:&err];
  int rows = 64, k = 256, tokens = 9, group = 64, rb = (k / group) * (2 + group / 4);
  id<MTLBuffer> W = [dev newBufferWithLength:rows * rb + 64 options:0];
  unsigned char *w = W.contents; srand(1); for (int i = 0; i < rows * rb + 64; i++) w[i] = rand() & 0xff;
  for (int r = 0; r < rows; r++) for (int b = 0; b < k / group; b++) { unsigned short h = 0x3000 + (rand() & 0x3ff); memcpy(w + r * rb + b * (2 + group / 4), &h, 2); }
  id<MTLBuffer> X = [dev newBufferWithLength:tokens * k * 4 options:0];
  float *x = X.contents; for (int i = 0; i < tokens * k; i++) x[i] = (rand() % 2001) / 1000.0f - 1.0f;
  id<MTLBuffer> O = [dev newBufferWithLength:64 * rows * 4 options:0]; memset(O.contents, 0, O.length);
  unsigned int info[22] = {0}; info[6] = rows; info[7] = k; info[8] = tokens; info[9] = rb; info[10] = group;
  id<MTLCommandQueue> q = [dev newCommandQueue]; id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:ps]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:X offset:0 atIndex:1]; [e setBuffer:O offset:0 atIndex:2];
  [e setBytes:info length:sizeof(info) atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
  printf("status %ld %s\n", (long)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "");
  float *o = O.contents;
  for (int t = 0; t < 2; t++) { for (int r = 0; r < 6; r++) printf(" %8.3f", o[t * rows + r]); printf("\n"); }
  for (int t = 0; t < 9; t++) { for (int r = 0; r < rows; r++) putchar(o[t * rows + r] != 0 ? (o[t*rows+r] > 0 ? '+' : '-') : '0'); putchar(10); }
  double s = 0; for (int i = 0; i < tokens * rows; i++) s += o[i] * (1 + i % 7); printf("checksum %.6f\n", s);
}}
