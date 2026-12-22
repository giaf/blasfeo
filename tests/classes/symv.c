// CLASS_SYMV (and CLASS_SYMV_MN, see symv_mn.c)
//
// z = beta*y + alpha*A*x, with A symmetric and only its lower triangle referenced (symv_l), or
// with A the m x n lower trapezoidal part of a symmetric matrix (symv_l_mn).
// The result vector is copied into a column of D; entries of z past the end of the result must
// stay untouched, so a few of them are copied as well and compared against the reference.

#define SYMV_GUARD 8

static int symv_m;

void call_routines(struct RoutineArgs *args)
	{
	int ii;
	int m = args->m;
	int n = args->n;
	if(n>m) // A is lower trapezoidal: n<=m
		n = m;
	int len = m+SYMV_GUARD;
	REAL beta = 0.5;

	struct VEC sx, sy, sz, rx, ry, rz;
	ALLOCATE_VEC(len, &sx);
	ALLOCATE_VEC(len, &sy);
	ALLOCATE_VEC(len, &sz);
	ALLOCATE_VEC(len, &rx);
	ALLOCATE_VEC(len, &ry);
	ALLOCATE_VEC(len, &rz);
	for(ii=0; ii<len; ii++)
		{
		VECEL(&sx, ii) = VECEL(&rx, ii) = 1.0+0.25*ii;
		VECEL(&sy, ii) = VECEL(&ry, ii) = 2.0+0.5*ii;
		VECEL(&sz, ii) = VECEL(&rz, ii) = -1.0; // guard value
		}

	// routine call
	//
#if defined(SYMV_MN)
	BLASFEO(ROUTINE)(m, n, args->alpha, args->sA, args->ai, args->aj, &sx, 0, beta, &sy, 0, &sz, 0);
	BLASFEO(REF(ROUTINE))(m, n, args->alpha, args->rA, args->ai, args->aj, &rx, 0, beta, &ry, 0, &rz, 0);
#else
	(void) n;
	BLASFEO(ROUTINE)(m, args->alpha, args->sA, args->ai, args->aj, &sx, 0, beta, &sy, 0, &sz, 0);
	BLASFEO(REF(ROUTINE))(m, args->alpha, args->rA, args->ai, args->aj, &rx, 0, beta, &ry, 0, &rz, 0);
#endif

	// result and guard entries into the first column of D
	for(ii=0; ii<len; ii++)
		{
		BLASFEO_MATEL(args->sD, args->di+ii, args->dj) = VECEL(&sz, ii);
		BLASFEO_MATEL(args->rD, args->di+ii, args->dj) = VECEL(&rz, ii);
		}
	symv_m = m;
	args->m = len;
	args->n = 1;

	FREE_VEC(&sx);
	FREE_VEC(&sy);
	FREE_VEC(&sz);
	FREE_VEC(&rx);
	FREE_VEC(&ry);
	FREE_VEC(&rz);
	}



void print_routine(struct RoutineArgs *args)
	{
#if defined(SYMV_MN)
	printf("blasfeo_%s(%d, n, %f, A, %d, %d, x, 0, beta, y, 0, z, 0);\n", string(ROUTINE), symv_m, args->alpha, args->ai, args->aj);
#else
	printf("blasfeo_%s(%d, %f, A, %d, %d, x, 0, beta, y, 0, z, 0);\n", string(ROUTINE), symv_m, args->alpha, args->ai, args->aj);
#endif
	printf("(rows %d to %d of the compared column are guard entries that must stay at -1)\n", symv_m, symv_m+SYMV_GUARD-1);
	}



void print_routine_matrices(struct RoutineArgs *args)
	{
	printf("\nPrint A:\n");
	blasfeo_print_xmat_debug(symv_m, symv_m, args->sA, args->ai, args->aj, 0, 0, 0, "HP");
	blasfeo_print_xmat_debug(symv_m, symv_m, args->rA, args->ai, args->aj, 0, 0, 0, "REF");

	printf("\nPrint z:\n");
	blasfeo_print_xmat_debug(args->m, 1, args->sD, args->di, args->dj, 0, 0, 0, "HP");
	blasfeo_print_xmat_debug(args->m, 1, args->rD, args->di, args->dj, 0, 0, 0, "REF");
	}



void set_test_args(struct TestArgs *targs)
	{
	// small sizes, where the edge cases of the kernels are
	targs->ni0 = 1;
	targs->nis = 26;
#if defined(SYMV_MN)
	targs->nj0 = 1;
	targs->njs = 26;
#endif

	// row offsets of A, multiple of the panel size included
	targs->ais = 9;
	targs->xjs = 2;

	// alpha = 1.0, 0.0, 0.0001
	targs->alphas = 3;
	}
