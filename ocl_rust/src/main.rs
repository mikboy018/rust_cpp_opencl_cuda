extern crate ocl;
use ocl::ProQue;
use std::time::Instant;

const OCL_SRC: &str = r#"
__kernel void add(__global float* buffer, float scalar) {
    buffer[get_global_id(0)] += scalar;
}
"#;

fn trivial_ocl(loop_count: u128, dim: usize) -> ocl::Result<()> {
    println!("******************************************************************************");
    println!("OpenCL Kernel [from Rust] {} iterations, {} array size",loop_count,dim);
   
    let pro_que = ProQue::builder()
        .src(OCL_SRC)
        .dims(dim)
        .build()?;

    let buffer = pro_que.create_buffer::<f32>()?;

    let kernel = pro_que.kernel_builder("add")
        .arg(&buffer)
        .arg(12345.0f32)
        .build()?;
    
    println!("\tBegin");
    let now = Instant::now();
    let mut i = 0u128;
    while i < loop_count{
        unsafe { kernel.enq()?; }  
        i += 1;
    }
    pro_que.queue().finish()?;
    println!("\tEnd");
    let mut vec = vec![0.0f32; buffer.len()];
    buffer.read(&mut vec).enq()?;
    
    let elapsed = now.elapsed().as_nanos();
    println!("The value at index [{}] is now '{}'!", dim-1, vec[dim-1]);
    println!("Total Runtime: {:?}, Average Runtime: {:?}",elapsed,elapsed/loop_count);
    println!("******************************************************************************");
    Ok(())
}

fn main(){
    let dim = 1<<24;
    let _ = trivial_ocl(1, dim);
    let _ = trivial_ocl(100, dim);
    let _ = trivial_ocl(1000, dim);
    let _ = trivial_ocl(10000, dim);
    let _ = trivial_ocl(100000, dim);
}