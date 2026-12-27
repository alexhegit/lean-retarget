// Compiled CPU kernels of the compact iLQR: native rollout, captured derivatives,
// Riccati sweep and inverse seed. Built once per host by native/library.py.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void scipy_cblas_dgemm(int, int, int, int, int, int, double,
                                    const double*, int, const double*, int,
                                    double, double*, int);
extern "C" void scipy_dpotrf_(const char*, const int*, double*, const int*, int*);
extern "C" void scipy_dpotrs_(const char*, const int*, const int*, const double*,
                              const int*, double*, const int*, int*);

void matmul(double* out, const double* a, const double* b, int m, int k, int n) {
  // CBLAS row-major, both operands untransposed.
  scipy_cblas_dgemm(101,111,111,m,n,k,1,a,k,b,n,0,out,n);
}

// Pose servos: per joint its qpos and dof address and gains (kp_t, kd_t, kp_r, kd_r). A pose
// joint is a free joint commanded by its world pose. Write h2r's explicit SE(3) spring-damper,
// F = kp_t (p* - p) - kd_t v in the world frame and tau = kp_r e - kd_r w in the hand frame,
// e the shortest rotation from the current to the target orientation.
void servo_force(const mjModel* m,mjData* d,const double* target,int servos,
                 const int* joints,const double* gains) {
  for(int k=0;k<servos;++k) {
    const int q=joints[2*k],v=joints[2*k+1];
    const double* g=gains+4*k;
    double quat[4],conjugate[4],relative[4],error[3];
    mju_copy4(quat,d->qpos+q+3); mju_normalize4(quat);
    mju_negQuat(conjugate,quat);
    mju_mulQuat(relative,conjugate,target+q+3);
    if(relative[0]<0) for(int i=0;i<4;++i) relative[i]=-relative[i];
    mju_quat2Vel(error,relative,1.0);
    for(int i=0;i<3;++i) {
      d->qfrc_applied[v+i]=g[0]*(target[q+i]-d->qpos[q+i])-g[1]*d->qvel[v+i];
      d->qfrc_applied[v+3+i]=g[2]*error[i]-g[3]*d->qvel[v+3+i];
    }
  }
}

// Targets have the qpos layout. Scalar joints solve their position actuator; a pose joint
// inverts its servo in closed form at the interval midpoint.
extern "C" void inverse_seed_batch(const mjModel* m,mjData* d,int count,
    const double* q,const double* v,const double* time,double* controls,
    int servos,const int* joints,const double* gains) {
  const int nq=m->nq,nv=m->nv;
  for(int t=0;t<count;++t) {
    const double dt=time[t+1]-time[t];
    for(int j=0;j<nq;++j) d->qpos[j]=(q[t*nq+j]+q[(t+1)*nq+j])/2;
    for(int j=0;j<nv;++j) {
      d->qvel[j]=(v[t*nv+j]+v[(t+1)*nv+j])/2;
      d->qacc[j]=(v[(t+1)*nv+j]-v[t*nv+j])/dt;
    }
    for(int k=0;k<servos;++k) {
      // Orientation midpoint: half the rotation from frame t to frame t+1.
      const int a=joints[2*k]+3;
      double half[3];
      mju_copy4(d->qpos+a,q+t*nq+a);
      mju_subQuat(half,q+(t+1)*nq+a,q+t*nq+a);
      mju_quatIntegrate(d->qpos+a,half,0.5);
    }
    mj_inverse(m,d);
    double* out=controls+t*nq;
    for(int i=0;i<m->nu;++i) {
      const int joint=m->actuator_trnid[2*i],p=m->jnt_qposadr[joint],j=m->jnt_dofadr[joint];
      out[p]=(d->qfrc_inverse[j]-m->actuator_biasprm[10*i]
          -m->actuator_biasprm[10*i+1]*d->qpos[p]-m->actuator_biasprm[10*i+2]*d->qvel[j])
          /m->actuator_gainprm[10*i];
    }
    for(int k=0;k<servos;++k) {
      const int a=joints[2*k],j=joints[2*k+1];
      const double* g=gains+4*k;
      double rotation[3];
      for(int i=0;i<3;++i) {
        out[a+i]=d->qpos[a+i]+(d->qfrc_inverse[j+i]+g[1]*d->qvel[j+i])/g[0];
        rotation[i]=(d->qfrc_inverse[j+3+i]+g[3]*d->qvel[j+3+i])/g[2];
      }
      mju_copy4(out+a+3,d->qpos+a+3);
      mju_quatIntegrate(out+a+3,rotation,1.0);
    }
  }
}

// Actions have the qpos layout (na = nq) and their feedback lives in the tangent (nv per
// action); states are [qpos, qvel, previous action, action before it]. Differences and the
// feedback update use mj_differentiatePos and mj_integratePos: subtraction and addition on
// scalar joints, body-frame rotations on free joints. ctrl takes the scalar targets via
// ctrl_columns.
extern "C" int feedback_rollout(const mjModel* m, mjData* d, int count, const int* steps,
    const double* controls, const double* nominal, const double* feedforward,
    const double** feedback,int groups,const int* sizes,const int* zi,const int* ui,
    const double* sx, const double* su, const double* ranges,
    double alpha, const double* previous, double* states, double* actions, double* warm,
    int capture_groups,const int* capture_sizes,const int* capture_indices,double* dynamics,
    const int* ctrl_columns,int servos,const int* servo_joints,const double* servo_gains) {
  const int nq=m->nq,nv=m->nv,nu=m->nu,na=nq,nx=nq+nv,nz=nx+2*na;
  std::vector<double> delta(4*nv),correction(nv),tangent(nv);
  std::vector<double> mass(dynamics?nv*nv:0),constraints(dynamics?3*nv:0);
  int capture_width=0;
  for(int g=0;g<capture_groups;++g) capture_width+=capture_sizes[g]*(capture_sizes[g]+3);
  mju_copy(states,d->qpos,nq); mju_copy(states+nq,d->qvel,nv);
  mju_copy(states+nx,previous,2*na); mju_copy(warm,d->qacc_warmstart,nv);
  double expected=d->time;
  for(int t=0;t<count;++t) {
    double* current=states+t*nz;
    double* next=current+nz;
    double* action=actions+t*na;
    mju_copy(action,controls+t*na,na);
    if(nominal) {
      const double* reference=nominal+t*nz;
      mj_differentiatePos(m,delta.data(),1,reference,current);
      for(int i=0;i<nv;++i) delta[nv+i]=current[nq+i]-reference[nq+i];
      mj_differentiatePos(m,delta.data()+2*nv,1,reference+nx,current+nx);
      mj_differentiatePos(m,delta.data()+3*nv,1,reference+nx+na,current+nx+na);
      for(int i=0;i<4*nv;++i) delta[i]/=sx[i];
      std::fill(correction.begin(),correction.end(),0);
      int iz=0,iu=0;
      for(int group=0;group<groups;++group) {
        const int ng=sizes[2*group],zg=sizes[2*group+1];
        const double* gain=feedback[group]+t*ng*zg;
        for(int j=0;j<ng;++j) {
          double value=0;
          for(int k=0;k<zg;++k) value+=gain[j*zg+k]*delta[zi[iz+k]];
          correction[ui[iu+j]]=value;
        }
        iz+=zg; iu+=ng;
      }
      for(int i=0;i<nv;++i) tangent[i]=su[i]*(alpha*feedforward[t*nv+i]+correction[i]);
      mj_integratePos(m,action,tangent.data(),1);
    }
    for(int i=0;i<na;++i) action[i]=std::clamp(action[i],ranges[2*i],ranges[2*i+1]);
    for(int i=0;i<nu;++i) d->ctrl[i]=action[ctrl_columns[i]];
    for(int s=0;s<steps[t];++s) {
      servo_force(m,d,action,servos,servo_joints,servo_gains);
      mj_step(m,d);
      if(s==0 && dynamics) {
        // mj_step leaves mass and constraint quantities at this substep's input
        // state. Save the actual nominal active set before the next substep.
        mj_fullM(m,d,mass.data());
        std::fill(constraints.begin(),constraints.end(),0);
        for(int r=0;r<d->nefc;++r) {
          if(d->efc_state[r]!=mjCNSTRSTATE_QUADRATIC) continue;
          int j=d->efc_id[r];
          if(d->efc_type[r]==mjCNSTR_LIMIT_JOINT) j=m->jnt_dofadr[j];
          else if(d->efc_type[r]!=mjCNSTR_FRICTION_DOF) return 3;
          constraints[j]+=d->efc_D[r];
          constraints[nv+j]+=d->efc_D[r]*d->efc_KBIP[4*r]*d->efc_KBIP[4*r+2];
          constraints[2*nv+j]+=d->efc_D[r]*d->efc_KBIP[4*r+1];
        }
        double* dest=dynamics+t*capture_width;
        const int* ids=capture_indices;
        for(int g=0;g<capture_groups;++g) {
          const int n=capture_sizes[g];
          for(int i=0;i<n;++i) for(int j=0;j<n;++j) dest[i*n+j]=mass[ids[i]*nv+ids[j]];
          for(int i=0;i<3;++i) for(int j=0;j<n;++j) dest[n*n+i*n+j]=constraints[i*nv+ids[j]];
          dest+=n*(n+3); ids+=n;
        }
      }
    }
    expected+=steps[t]*m->opt.timestep;
    if(std::abs(d->time-expected)>1e-9) return 1;
    mju_copy(next,d->qpos,nq); mju_copy(next+nq,d->qvel,nv);
    for(int i=0;i<nx;++i) if(!std::isfinite(next[i])) return 2;
    mju_copy(next+nx,action,na); mju_copy(next+nx+na,current+nx,na);
    mju_copy(warm+(t+1)*nv,d->qacc_warmstart,nv);
  }
  return 0;
}

// coefficients: per dof stiffness, velocity coefficient, implicit damping and target gain
// (see layout.dof_coefficients); captured constraint terms are added to the first two.
extern "C" int captured_batch(const mjModel* m,int count,const double* input,const int* steps,
                              double* output_a,double* output_b,int pieces,const int* sizes,
                              const int* indices,double* packed,const double* coefficients) {
  const int n=m->nv,nx=2*n,width=n*(n+3);
  const double *stiffness=coefficients,*damping=coefficients+n,*implicit=coefficients+2*n,
               *target_gain=coefficients+3*n;
  const double h=m->opt.timestep;
  std::vector<double> fact(n*n),inverse(n*n),response(n*n),velocity(n*nx),actuation(n*n);
  std::vector<double> bottom(n*nx),bu(n*n);
  std::vector<double> local_a(packed?nx*nx:0),local_b(packed?nx*n:0);
  int packed_width=0;
  for(int p=0;p<pieces;++p) packed_width+=6*sizes[p]*sizes[p];
  for(int t=0;t<count;++t) {
    const double* mass=input+t*width;
    const double* c=mass+n*n;
    fact.assign(mass,mass+n*n);
    for(int j=0;j<n;++j) fact[j*n+j]+=c[j];
    int info=0; const char triangle='L';
    scipy_dpotrf_(&triangle,&n,fact.data(),&n,&info);
    if(info) return 2;
    std::fill(inverse.begin(),inverse.end(),0);
    for(int j=0;j<n;++j) inverse[j*n+j]=1;
    scipy_dpotrs_(&triangle,&n,&n,fact.data(),&n,inverse.data(),&n,&info);
    if(info) return 2;
    fact.assign(mass,mass+n*n);
    for(int j=0;j<n;++j) fact[j*n+j]+=h*implicit[j];
    scipy_dpotrf_(&triangle,&n,fact.data(),&n,&info);
    if(info) return 3;
    for(int j=0;j<n;++j) for(int i=0;i<n;++i) response[j*n+i]=(i==j)-c[i]*inverse[i*n+j];
    scipy_dpotrs_(&triangle,&n,&n,fact.data(),&n,response.data(),&n,&info);
    if(info) return 3;
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
      const double r=h*response[j*n+i];
      const double k=stiffness[j]+c[n+j];
      const double v=damping[j]+c[2*n+j];
      velocity[i*nx+j]=-r*k;
      velocity[i*nx+n+j]=(i==j)-r*v;
      actuation[i*n+j]=r*target_gain[j];
    }
    double* a=packed?local_a.data():output_a+t*nx*nx;
    double* b=packed?local_b.data():output_b+t*nx*n;
    for(int i=0;i<n*nx;++i) { a[i]=h*velocity[i]; a[n*nx+i]=velocity[i]; }
    for(int i=0;i<n;++i) a[i*nx+i]+=1;
    for(int i=0;i<n*n;++i) { b[i]=h*actuation[i]; b[n*n+i]=actuation[i]; }
    for(int s=1;s<steps[t];++s) {
      matmul(bottom.data(),velocity.data(),a,n,nx,nx);
      matmul(bu.data(),velocity.data(),b,n,nx,n);
      for(int i=0;i<n*nx;++i) { a[i]+=h*bottom[i]; a[n*nx+i]=bottom[i]; }
      for(int i=0;i<n*n;++i) { b[n*n+i]=bu[i]+actuation[i]; b[i]+=h*b[n*n+i]; }
    }
    if(packed) {
      double* dest=packed+t*packed_width;
      const int* ids=indices;
      for(int piece=0;piece<pieces;++piece) {
        const int np=sizes[piece];
        for(int i=0;i<2*np;++i) {
          const int row=ids[i%np]+(i>=np?n:0);
          for(int j=0;j<2*np;++j) dest[i*3*np+j]=a[row*nx+ids[j%np]+(j>=np?n:0)];
          for(int j=0;j<np;++j) dest[i*3*np+2*np+j]=b[row*n+ids[j]];
        }
        ids+=np; dest+=6*np*np;
      }
    }
  }
  return 0;
}

void gemm(int m,int n,int k,const double* a,int lda,const double* b,int ldb,
          double* c,int ldc,bool ta=false,bool tb=false,double alpha=1,double beta=0) {
  scipy_cblas_dgemm(101,ta?112:111,tb?112:111,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
}

struct BoxWorkspace {
  std::vector<double> grad,lower,upper,direction,candidate,sub,rhs;
  std::vector<int> free;
  explicit BoxWorkspace(int n):grad(n),lower(n),upper(n),direction(n),candidate(n),sub(n*n),rhs(n) {}
};

int bounded_step(const double* h,const double* g,int n,double* step,BoxWorkspace& w) {
  for(int j=0;j<n;++j) step[j]=std::clamp(0.0,w.lower[j],w.upper[j]);
  for(int iteration=0;iteration<100;++iteration) {
    w.free.clear(); double residual=0;
    for(int j=0;j<n;++j) {
      double grad=g[j];
      for(int k=0;k<n;++k) grad+=h[j*n+k]*step[k];
      w.grad[j]=grad;
      if(!((step[j]<=w.lower[j]+1e-12 && grad>=0) || (step[j]>=w.upper[j]-1e-12 && grad<=0)))
        w.free.push_back(j);
      residual=std::max(residual,std::abs(step[j]-std::clamp(step[j]-grad,w.lower[j],w.upper[j])));
    }
    if(residual<=1e-9) return 0;
    const int nf=w.free.size(),nrhs=1; const char triangle='L'; int info=0;
    if(!nf) return 3;
    for(int j=0;j<nf;++j) {
      w.rhs[j]=-w.grad[w.free[j]];
      for(int k=0;k<nf;++k) w.sub[j*nf+k]=h[w.free[j]*n+w.free[k]];
    }
    scipy_dpotrf_(&triangle,&nf,w.sub.data(),&nf,&info);
    if(info) return 2;
    scipy_dpotrs_(&triangle,&nf,&nrhs,w.sub.data(),&nf,w.rhs.data(),&nf,&info);
    if(info) return 2;
    std::fill(w.direction.begin(),w.direction.end(),0);
    for(int j=0;j<nf;++j) w.direction[w.free[j]]=w.rhs[j];
    double value=0;
    for(int j=0;j<n;++j) value+=0.5*(g[j]+w.grad[j])*step[j];
    bool accepted=false;
    for(int exponent=0;exponent<30;++exponent) {
      const double alpha=std::ldexp(1.0,-exponent);
      double trial=0,slope=0;
      for(int j=0;j<n;++j) {
        w.candidate[j]=std::clamp(step[j]+alpha*w.direction[j],w.lower[j],w.upper[j]);
        slope+=w.grad[j]*(w.candidate[j]-step[j]);
      }
      for(int j=0;j<n;++j) {
        double grad=g[j];
        for(int k=0;k<n;++k) grad+=0.5*h[j*n+k]*w.candidate[k];
        trial+=grad*w.candidate[j];
      }
      if(trial<=value+1e-4*slope+1e-15) {
        mju_copy(step,w.candidate.data(),n); accepted=true; break;
      }
    }
    if(!accepted) return 3;
  }
  return 3;
}

extern "C" int compact_riccati(int horizon,int p,int n,const double* a,const double* b,
    const double* gradients,const double* diagonal,const double* ugrad,const double* coefficients,
    const double* factors,const double* controls,const double* bounds,double damping,
    double* steps,double* gains,double* predicted) {
  const int z=p+2*n;
  std::vector<double> vx(z),vxx(z*z,0),qx(z),qxx(z*z),qu(n),quu(n*n),qux(n*z);
  std::vector<double> va(p*p),vb(z*n),cross(p*n),factor(n*n),rhs((z+1)*n);
  std::vector<double> regularized(n*n);
  BoxWorkspace box(n);
  mju_copy(vx.data(),gradients+horizon*z,z);
  for(int j=0;j<p;++j) vxx[j*z+j]=diagonal[horizon*p+j];
  predicted[0]=predicted[1]=0;
  for(int t=horizon-1;t>=0;--t) {
    const double* ax=a+t*p*p; const double* bu=b+t*p*n;
    mju_copy(qx.data(),gradients+t*z,z);
    for(int j=0;j<p;++j) for(int k=0;k<p;++k) qx[j]+=ax[k*p+j]*vx[k];
    for(int j=0;j<n;++j) {
      qx[p+j]+=vx[p+n+j];
      qu[j]=vx[p+j]+ugrad[t*n+j];
      for(int k=0;k<p;++k) qu[j]+=bu[k*n+j]*vx[k];
    }
    std::fill(qxx.begin(),qxx.end(),0);
    gemm(p,p,p,vxx.data(),z,ax,p,va.data(),p);
    gemm(p,p,p,ax,p,va.data(),p,qxx.data(),z,true);
    gemm(p,n,p,ax,p,vxx.data()+p+n,z,cross.data(),n,true);
    for(int j=0;j<p;++j) for(int k=0;k<n;++k)
      qxx[j*z+p+k]=qxx[(p+k)*z+j]=cross[j*n+k];
    for(int j=0;j<n;++j) for(int k=0;k<n;++k)
      qxx[(p+j)*z+p+k]=vxx[(p+n+j)*z+p+n+k];
    gemm(z,n,p,vxx.data(),z,bu,n,vb.data(),n);
    for(int j=0;j<z;++j) for(int k=0;k<n;++k) vb[j*n+k]+=vxx[j*z+p+k];
    gemm(n,n,p,bu,n,vb.data(),n,quu.data(),n,true);
    for(int j=0;j<n;++j) for(int k=0;k<n;++k) quu[j*n+k]+=vb[(p+j)*n+k];
    std::fill(qux.begin(),qux.end(),0);
    gemm(n,p,p,vb.data(),n,ax,p,qux.data(),z,true);
    for(int j=0;j<n;++j) for(int k=0;k<n;++k) qux[j*z+p+k]=vb[(p+n+k)*n+j];
    for(int j=0;j<p;++j) qxx[j*z+j]+=diagonal[t*p+j];
    const double c0=coefficients[t*3],c1=coefficients[t*3+1],c2=coefficients[t*3+2];
    for(int j=0;j<n;++j) {
      const double f=factors[t*n+j];
      qxx[(p+j)*z+p+j]+=f*c0*c0;
      qxx[(p+n+j)*z+p+n+j]+=f*c1*c1;
      qxx[(p+j)*z+p+n+j]+=f*c0*c1;
      qxx[(p+n+j)*z+p+j]+=f*c0*c1;
      quu[j*n+j]+=f*c2*c2;
      qux[j*z+p+j]+=f*c2*c0;
      qux[j*z+p+n+j]+=f*c2*c1;
    }
    for(int j=0;j<n;++j) for(int k=0;k<j;++k)
      quu[j*n+k]=quu[k*n+j]=(quu[j*n+k]+quu[k*n+j])/2;
    regularized=quu;
    for(int j=0;j<n;++j) regularized[j*n+j]+=damping;
    factor=regularized;
    const char triangle='L'; int info=0,nrhs=z+1;
    scipy_dpotrf_(&triangle,&n,factor.data(),&n,&info);
    if(info) return 2;
    for(int j=0;j<n;++j) {
      rhs[j]=-qu[j];
      for(int k=0;k<z;++k) rhs[(k+1)*n+j]=-qux[j*z+k];
    }
    scipy_dpotrs_(&triangle,&n,&nrhs,factor.data(),&n,rhs.data(),&n,&info);
    if(info) return 2;
    double* step=steps+t*n; double* gain=gains+t*n*z;
    bool bounded=false;
    for(int j=0;j<n;++j) {
      step[j]=rhs[j];
      box.lower[j]=bounds[2*j]-controls[t*n+j]; box.upper[j]=bounds[2*j+1]-controls[t*n+j];
      bounded|=step[j]<box.lower[j] || step[j]>box.upper[j];
      for(int k=0;k<z;++k) gain[j*z+k]=rhs[(k+1)*n+j];
    }
    if(bounded) {
      const int status=bounded_step(regularized.data(),qu.data(),n,step,box);
      if(status) return status;
      std::fill(gain,gain+n*z,0);
      const int nf=box.free.size(); nrhs=z;
      if(nf) {
        for(int j=0;j<nf;++j) {
          for(int k=0;k<nf;++k) factor[j*nf+k]=regularized[box.free[j]*n+box.free[k]];
          for(int k=0;k<z;++k) rhs[k*nf+j]=-qux[box.free[j]*z+k];
        }
        scipy_dpotrf_(&triangle,&nf,factor.data(),&nf,&info);
        if(info) return 2;
        scipy_dpotrs_(&triangle,&nf,&nrhs,factor.data(),&nf,rhs.data(),&nf,&info);
        if(info) return 2;
        for(int j=0;j<nf;++j) for(int k=0;k<z;++k) gain[box.free[j]*z+k]=rhs[k*nf+j];
      }
    }
    for(int j=0;j<n;++j) {
      predicted[0]+=qu[j]*step[j];
    }
    for(int j=0;j<n;++j) for(int k=0;k<n;++k)
      predicted[1]+=0.5*step[j]*quu[j*n+k]*step[k];
    for(int j=0;j<n*z;++j) qux[j]-=damping*gain[j];
    for(int j=0;j<z;++j) {
      vx[j]=qx[j];
      for(int k=0;k<n;++k) vx[j]+=qux[k*z+j]*step[k];
    }
    gemm(z,z,n,qux.data(),z,gain,z,qxx.data(),z,true,false,1,1);
    for(int j=0;j<z;++j) for(int k=0;k<z;++k)
      vxx[j*z+k]=(qxx[j*z+k]+qxx[k*z+j])/2;
  }
  return 0;
}
