extern crate ocl;
extern crate quanta;
use cudarc::driver::{CudaDevice, DriverError, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;
use ocl::ProQue;
use quanta::Clock;

const PTX_SRC: &str = "
extern \"C\" __global__ void addVal(float * array, float val, size_t N) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    for(int i = x; i < N; i+=stride){
        array[i] += val;
    }
}
";

fn trivial_ocl(loop_count: u32, dim: usize) -> ocl::Result<()> {
    println!("***************************************");
    println!("OpenCL Kernel {} iterations, {} array size:",loop_count,dim);
    
    let src = r#"
        __kernel void add(__global float* buffer, float scalar) {
            buffer[get_global_id(0)] += scalar;
        }
    "#;
   
    let pro_que = ProQue::builder()
        .src(src)
        .dims(dim)
        .build()?;

    let buffer = pro_que.create_buffer::<f32>()?;

    let kernel = pro_que.kernel_builder("add")
        .arg(&buffer)
        .arg(12345.0f32)
        .build()?;
    
    let clock = Clock::new();
    println!("\tBegin");
    let start = clock.now();
    let mut i = 0u32;
    while i < loop_count{
        unsafe { kernel.enq()?; }  
        i += 1;
    }
    let mut vec = vec![0.0f32; buffer.len()];
    buffer.read(&mut vec).enq()?;
    let stop = clock.now();

    println!("\tEnd\nThe value at index [{}] is now '{}'!", dim-1, vec[dim-1]);
    println!("Total Runtime: {:?}, Average Runtime: {:?}",stop.duration_since(start),stop.duration_since(start)/loop_count);
    println!("***************************************");
    Ok(())
}

fn trivial_cuda(loop_count: u32, dim: usize) -> Result<(), DriverError>{
    println!("***************************************");
    println!("CUDA Kernel {} iterations, {} array size:",loop_count,dim);
    
    let ptx = compile_ptx(PTX_SRC).unwrap();

    let dev = CudaDevice::new(0)?;

    dev.load_ptx(ptx, "addVal", &["addVal"])?;

    let f = dev.get_func("addVal","addVal").unwrap();
    let mut a_host = vec![0.0f32; dim];
    let mut a_dev = dev.htod_sync_copy(&a_host)?;

    let cfg = LaunchConfig{
        block_dim: (512,1,1),
        grid_dim: ((dim/512) as u32,1,1),
        shared_mem_bytes: 0,
    };
    
    let clock = Clock::new();

    let start = clock.now();
    println!("\tBegin");
    let mut i = 0;
    while i < loop_count{
        unsafe { f.clone().launch(cfg, (&mut a_dev, 12345.0f32, dim)) }?;
        i += 1;
    }

    dev.dtoh_sync_copy_into(&a_dev, &mut a_host)?;
    let stop = clock.now();
    println!("\tEnd\nThe value at index [{}] is now '{}'!", dim-1, a_host[dim-1]);
    println!("Total Runtime: {:?}, Average Runtime: {:?}",stop.duration_since(start),stop.duration_since(start)/loop_count);
    println!("***************************************");
    Ok(())
}

fn main(){
    let _ = trivial_ocl(1, 1<<30);
    let _ = trivial_cuda(1, 1<<30);
    let _ = trivial_ocl(100, 1<<30);
    let _ = trivial_cuda(100, 1<<30);
    let _ = trivial_ocl(1000, 1<<30);
    let _ = trivial_cuda(1000, 1<<30);
}